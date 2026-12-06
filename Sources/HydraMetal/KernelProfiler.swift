import Foundation
import Metal

/// GPU time per kernel, for finding where a decoding step goes (M-081).
///
/// `HYDRA_PROFILE_KERNELS=1` gives every dispatch its own compute encoder with a timestamp at
/// its start and end, which Apple GPUs support where per-dispatch sampling is not. The extra
/// encoders cost a little, so the totals run slightly above an unprofiled step; the
/// proportions are what this is for. Off, nothing here runs.
public final class KernelProfiler: @unchecked Sendable {

    public static let enabled = ProcessInfo.processInfo.environment["HYDRA_PROFILE_KERNELS"] != nil

    private let device: MTLDevice
    private let samples: MTLCounterSampleBuffer?
    private let capacity = 4096  // the most a sample buffer may hold on Apple GPUs (32 KiB)
    private var cursor = 0
    /// Encoders waiting for their command buffer to finish: name and first sample index.
    private var pending: [(buffer: ObjectIdentifier, name: String, index: Int)] = []
    private var totals: [String: (seconds: Double, count: Int)] = [:]
    private let lock = NSLock()

    init(device: MTLDevice) {
        self.device = device
        guard Self.enabled, device.supportsCounterSampling(.atStageBoundary),
            let set = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue })
        else { samples = nil; return }
        let descriptor = MTLCounterSampleBufferDescriptor()
        descriptor.counterSet = set
        descriptor.storageMode = .shared
        descriptor.sampleCount = capacity
        samples = try? device.makeCounterSampleBuffer(descriptor: descriptor)
    }

    /// A new encoder on `commandBuffer` timed under `name`, or nil when not profiling.
    func encoder(for commandBuffer: MTLCommandBuffer, name: String) -> MTLComputeCommandEncoder? {
        guard let samples else { return nil }
        lock.lock()
        defer { lock.unlock() }
        if cursor + 2 > capacity { return nil }
        let descriptor = MTLComputePassDescriptor()
        let attachment = descriptor.sampleBufferAttachments[0]!
        attachment.sampleBuffer = samples
        attachment.startOfEncoderSampleIndex = cursor
        attachment.endOfEncoderSampleIndex = cursor + 1
        guard let encoder = commandBuffer.makeComputeCommandEncoder(descriptor: descriptor)
        else { return nil }
        pending.append((ObjectIdentifier(commandBuffer), name, cursor))
        cursor += 2
        return encoder
    }

    /// Reads the timestamps of a finished command buffer's encoders.
    func finished(_ commandBuffer: MTLCommandBuffer) {
        guard let samples else { return }
        lock.lock()
        defer { lock.unlock() }
        let id = ObjectIdentifier(commandBuffer)
        let mine = pending.filter { $0.buffer == id }
        guard !mine.isEmpty else { return }
        pending.removeAll { $0.buffer == id }
        let lo = mine.map(\.index).min()!, hi = mine.map(\.index).max()! + 2
        guard let data = try? samples.resolveCounterRange(lo..<hi) else { return }
        data.withUnsafeBytes { raw in
            let stamps = raw.bindMemory(to: MTLCounterResultTimestamp.self)
            for entry in mine {
                let start = stamps[entry.index - lo].timestamp
                let end = stamps[entry.index - lo + 1].timestamp
                guard start != MTLCounterErrorValue, end != MTLCounterErrorValue, end > start
                else { continue }
                let seconds = Double(end - start) / 1e9
                let old = totals[entry.name] ?? (0, 0)
                totals[entry.name] = (old.seconds + seconds, old.count + 1)
            }
        }
        if pending.isEmpty { cursor = 0 }
    }

    public func reset() {
        lock.lock()
        totals.removeAll()
        lock.unlock()
    }

    /// The kernels by total time, `per` units (tokens) dividing the totals.
    public func report(per units: Int, top: Int = 25) -> String {
        lock.lock()
        defer { lock.unlock() }
        guard samples != nil else { return "kernel profiling unavailable on this device\n" }
        let all = totals.values.reduce(0) { $0 + $1.seconds }
        var out = String(
            format: "  GPU time by kernel, %.1f ms a token in all (profiled encoders)\n",
            all / Double(max(units, 1)) * 1000)
        out += "    kernel                          ms a token   count a token   µs each   share\n"
        for (name, entry) in totals.sorted(by: { $0.value.seconds > $1.value.seconds }).prefix(top) {
            out += String(
                format: "    %-32@ %8.2f   %10.0f   %9.1f   %4.1f %%\n",
                name as NSString, entry.seconds / Double(max(units, 1)) * 1000,
                Double(entry.count) / Double(max(units, 1)),
                entry.seconds / Double(max(entry.count, 1)) * 1e6, entry.seconds / all * 100)
        }
        return out
    }
}
