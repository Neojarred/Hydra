import Foundation
import HydraCore
import HydraFormat

/// Installs Qwen 4's multi-token prediction layer beside an installed model (D-030).
///
/// The unsloth conversion the model comes from drops the `mtp.*` tensors. The mlx-community
/// one keeps them, 76 tensors and 510 MB spread over three of its seven shards, and the rest
/// of that repository is a second copy of the model this one already has. So only those
/// tensors are read, each by a range request, and the result is installed as a one-layer
/// model of its own in the installation's `mtp` folder, through the same plan and repacker as
/// any model: its layout, its expert file and its manifest are the runtime's ordinary ones.
///
/// Two differences of encoding are settled on the way, both exactly:
///
/// - The hyper-connections' four inject rows are a tensor of their own here, where the model's
///   checkpoint appends them to `input_mix_weight_down`. Rows quantize independently, so
///   appending them reproduces that layout bit for bit.
/// - The shared expert is quantized in groups of 128 and everything else in 64. A group of 128
///   with scale `s` and bias `b` is two groups of 64 with the same `s` and `b`, so each scale
///   and bias is written twice and the packed weights are untouched.
public struct Qwen4MTPInstaller: Sendable {

    public static let repo = "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"
    public static let folder = "mtp"

    public let client: HuggingFaceClient
    public let config: Qwen35MoeConfig

    public init(
        client: HuggingFaceClient = HuggingFaceClient(),
        config: Qwen35MoeConfig = .qwen4A3BMTP
    ) {
        self.client = client
        self.config = config
    }

    public enum InstallError: Error, CustomStringConvertible {
        case missing(String)
        case unexpected(String)

        public var description: String {
            switch self {
            case .missing(let name): return "the MTP checkpoint has no \(name)"
            case .unexpected(let what): return "the MTP checkpoint is not as expected: \(what)"
            }
        }
    }

    /// Whether `model` (a `.hydra` directory) already has its drafter.
    public static func isInstalled(in model: URL) -> Bool {
        FileManager.default.fileExists(
            atPath: model.appending(path: "\(folder)/manifest.json").path)
    }

    private struct Tensor {
        var dtype: SafetensorsHeader.DType
        var shape: [Int]
        var data: Data
    }

    /// Fetches, converts and installs. `progress` receives bytes fetched and the total.
    public func install(
        into model: URL, progress: (@Sendable (Int, Int) -> Void)? = nil
    ) async throws {
        let destination = model.appending(path: Self.folder)
        if Self.isInstalled(in: model) { return }

        let index = try await client.fetchIndex(repo: Self.repo)
        let names = index.weightMap.keys.filter { $0.hasPrefix("mtp.") }.sorted()
        guard !names.isEmpty else { throw InstallError.missing("mtp.* tensors") }
        var headers: [String: SafetensorsHeader] = [:]
        for shard in Set(names.compactMap { index.weightMap[$0] }).sorted() {
            headers[shard] = try await client.fetchHeader(repo: Self.repo, file: shard)
        }

        // --- Fetch, a tensor at a time; 510 MB in all, the largest 67 MB ---
        var total = 0
        for name in names {
            guard let shard = index.weightMap[name], let range = headers[shard]?.fileRange(of: name)
            else { throw InstallError.missing(name) }
            total += range.count
        }
        var done = 0
        var tensors: [String: Tensor] = [:]
        for name in names {
            guard let shard = index.weightMap[name], let header = headers[shard],
                let entry = header.tensors[name], let range = header.fileRange(of: name)
            else { throw InstallError.missing(name) }
            let data = try await client.fetchRange(repo: Self.repo, file: shard, range: range)
            tensors[name] = Tensor(dtype: entry.dtype, shape: entry.shape, data: data)
            done += range.count
            progress?(done, total)
        }

        // --- The inject rows, appended to the down projection they belong to ---
        for name in names where name.hasSuffix(".block_inject_weight.weight") {
            let inject = String(name.dropLast(".block_inject_weight.weight".count))
            for part in ["weight", "scales", "biases"] {
                let down = "\(inject).input_mix_weight_down.\(part)"
                guard var rows = tensors[down], let extra = tensors["\(inject).block_inject_weight.\(part)"]
                else { throw InstallError.missing("\(inject) \(part)") }
                guard rows.shape.count == 2, extra.shape.count == 2, rows.shape[1] == extra.shape[1]
                else { throw InstallError.unexpected("\(down) \(rows.shape) and \(extra.shape)") }
                rows.data.append(extra.data)
                rows.shape[0] += extra.shape[0]
                tensors[down] = rows
                tensors["\(inject).block_inject_weight.\(part)"] = nil
            }
        }

        // --- Groups of 128 as groups of 64 ---
        for name in tensors.keys.sorted() where name.contains(".mlp.shared_expert.") {
            guard name.hasSuffix(".scales") || name.hasSuffix(".biases"),
                let tensor = tensors[name], tensor.shape.count == 2
            else { continue }
            let weight = String(name.dropLast(".scales".count)) + ".weight"
            guard let words = tensors[weight]?.shape.last else { throw InstallError.missing(weight) }
            let cols = words * 4  // 8-bit: four values a word
            let groups = tensor.shape[1]
            guard cols / groups == 128 else { continue }
            var doubled = Data(capacity: tensor.data.count * 2)
            tensor.data.withUnsafeBytes { raw in
                let values = raw.bindMemory(to: UInt16.self)
                var out = [UInt16]()
                out.reserveCapacity(values.count * 2)
                for v in values { out.append(v); out.append(v) }
                out.withUnsafeBytes { doubled.append(contentsOf: $0) }
            }
            tensors[name] = Tensor(
                dtype: tensor.dtype, shape: [tensor.shape[0], groups * 2], data: doubled)
        }

        // --- Norm weights centred at one ---
        // This checkpoint stores every RMS norm's weight centred at zero, for a runtime that
        // multiplies by `1 + w`; the model's own conversion stores `1 + w`, which is what the
        // kernels read. Measured: the drafter's norms sit around zero and the model's around
        // one. Each is shifted here, rounded to BF16 as the model's conversion rounds it.
        for name in tensors.keys.sorted() where name.contains("norm") && name.hasSuffix(".weight") {
            guard let tensor = tensors[name], tensor.shape.count == 1, tensor.dtype == .bf16
            else { continue }
            var shifted = Data(capacity: tensor.data.count)
            tensor.data.withUnsafeBytes { raw in
                let values = raw.bindMemory(to: UInt16.self)
                var out = [UInt16]()
                out.reserveCapacity(values.count)
                for v in values {
                    let f = Float(bitPattern: UInt32(v) << 16) + 1
                    let bits = f.bitPattern
                    out.append(UInt16(truncatingIfNeeded: (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16))
                }
                out.withUnsafeBytes { shifted.append(contentsOf: $0) }
            }
            tensors[name] = Tensor(dtype: tensor.dtype, shape: tensor.shape, data: shifted)
        }

        // --- A local checkpoint of exactly what the layout asks for, then the repacker ---
        let staging = model.appending(path: "\(Self.folder).source")
        try? FileManager.default.removeItem(at: staging)
        try FileManager.default.createDirectory(at: staging, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: staging) }
        let file = "model.safetensors"
        try Self.writeSafetensors(tensors, to: staging.appending(path: file))
        var map: [String: String] = [:]
        for name in tensors.keys { map[name] = file }
        let indexJSON = try JSONSerialization.data(
            withJSONObject: ["metadata": ["total_size": tensors.values.reduce(0) { $0 + $1.data.count }],
                             "weight_map": map],
            options: [.sortedKeys])
        try indexJSON.write(to: staging.appending(path: "model.safetensors.index.json"))

        let localHeaders = [file: try SafetensorsHeader.read(contentsOf: staging.appending(path: file))]
        let plan = try RepackPlanFactory.plan(for: config, weightMap: map, headers: localHeaders)
        let problems = plan.validate(weightMap: map, declaredSourceTotal: nil)
        guard problems.isEmpty else {
            throw InstallError.unexpected(problems.map(\.description).joined(separator: "; "))
        }
        let repacker = StreamingRepacker(plan: plan, source: LocalDirectorySource(root: staging))
        try await repacker.run(destination: destination)
    }

    /// A safetensors file: the 8-byte header length, the JSON header, the tensors in order.
    private static func writeSafetensors(_ tensors: [String: Tensor], to url: URL) throws {
        var header: [String: Any] = [:]
        var cursor = 0
        let order = tensors.keys.sorted()
        for name in order {
            let tensor = tensors[name]!
            header[name] = [
                "dtype": tensor.dtype.rawValue, "shape": tensor.shape,
                "data_offsets": [cursor, cursor + tensor.data.count],
            ]
            cursor += tensor.data.count
        }
        var json = try JSONSerialization.data(withJSONObject: header, options: [.sortedKeys])
        // Padded to eight bytes with spaces, as the format allows, so the data is aligned.
        while json.count % 8 != 0 { json.append(0x20) }
        FileManager.default.createFile(atPath: url.path, contents: nil)
        let handle = try FileHandle(forWritingTo: url)
        defer { try? handle.close() }
        var length = UInt64(json.count).littleEndian
        try handle.write(contentsOf: Data(bytes: &length, count: 8))
        try handle.write(contentsOf: json)
        for name in order { try handle.write(contentsOf: tensors[name]!.data) }
    }
}
