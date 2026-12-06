import Foundation
import HydraCore
import Metal

/// Experts for a batch of a few tokens, read in for one layer and overwritten by the next.
///
/// Verifying four guesses touches the union of their experts, twenty-odd a layer where one
/// token touches eight. The slot cache holds eight a layer on a 24 GiB machine, because for
/// decoding the page cache does that job better (M-079), so the prefill's way of fitting a
/// larger union through it is to cycle half the slots at a time, each half its own command
/// buffer and its own wait: six waits a layer, 240 a pass, and 100 ms of a 200 ms verification
/// spent synchronizing. This holds a layer's whole union at once, so its experts go in a single
/// buffer, merged with the next layer's mixer the way decoding merges them.
///
/// One layer at a time is enough: by the time the CPU reads the next layer's choice, the
/// buffer that used these slots has completed.
///
/// **Copied, not mapped** (D-030). A buffer over the whole mapped layer file is what M-056
/// measured, on one layer; over forty, Metal wires each such buffer whole and the run paged in
/// the entire pool. A buffer a blob over the mapping avoided that, and still lost to copying in
/// the chat it was meant for: 264 ms a verification against 221, and a footprint of 3.7 GB
/// against 1.4, the touched pages counted against the process.
///
/// **Nothing is read ahead** (M-082). Guessing the next layer's experts and reading them into
/// a second bank during this layer's GPU work was measured and lost: the reads are page-cache
/// copies sharing memory bandwidth with the GPU, so overlapping them slows the GPU by about
/// what it saves in waiting.
final class ExpertStagingPool: @unchecked Sendable {

    private let root: URL
    private let slotBytes: Int
    private let device: MTLDevice
    private var descriptors: [Int: Int32] = [:]
    private var slots: [(memory: UnsafeMutableRawPointer, buffer: MTLBuffer)] = []
    private let lock = NSLock()

    init(root: URL, slotBytes: Int, device: MTLDevice) {
        self.root = root
        self.slotBytes = slotBytes
        self.device = device
    }

    deinit {
        for descriptor in descriptors.values { close(descriptor) }
        for slot in slots { free(slot.memory) }
    }

    var byteCount: Int { slots.count * slotBytes }

    private func descriptor(layer: Int) throws -> Int32 {
        if let open = descriptors[layer] { return open }
        let path = root.appending(path: String(format: "experts/layer_%02d.bin", layer)).path
        let descriptor = open(path, O_RDONLY)
        guard descriptor >= 0 else {
            throw ExpertSlotCache.CacheError.layerFileMissing(layer, errno: errno)
        }
        descriptors[layer] = descriptor
        return descriptor
    }

    /// Reads `experts` of `layer` in parallel and returns the buffer each now sits in, at
    /// offset zero. Grows to the largest union asked for, and never shrinks.
    func load(layer: Int, experts: [Int]) throws -> [Int: MTLBuffer] {
        while slots.count < experts.count {
            var pointer: UnsafeMutableRawPointer?
            guard posix_memalign(&pointer, MappedFile.pageSize, slotBytes) == 0,
                let memory = pointer
            else { throw ExpertSlotCache.CacheError.allocationFailed(bytes: slotBytes) }
            guard let buffer = device.makeBuffer(
                bytesNoCopy: memory, length: slotBytes, options: .storageModeShared,
                deallocator: nil)
            else {
                free(memory)
                throw ExpertSlotCache.CacheError.bufferCreationFailed(bytes: slotBytes)
            }
            slots.append((memory, buffer))
        }
        let file = try descriptor(layer: layer)
        let size = slotBytes
        let targets = slots
        var failure: Error?
        DispatchQueue.concurrentPerform(iterations: experts.count) { index in
            let memory = targets[index].memory
            let offset = off_t(experts[index] * size)
            var read = 0
            while read < size {
                let n = pread(file, memory.advanced(by: read), size - read, offset + off_t(read))
                if n <= 0 {
                    lock.lock()
                    failure = n < 0
                        ? ExpertSlotCache.CacheError.readFailed(
                            layer: layer, expert: experts[index], errno: errno)
                        : ExpertSlotCache.CacheError.shortRead(
                            layer: layer, expert: experts[index], expected: size, got: read)
                    lock.unlock()
                    return
                }
                read += n
            }
        }
        if let failure { throw failure }
        var placed: [Int: MTLBuffer] = [:]
        for (index, expert) in experts.enumerated() { placed[expert] = slots[index].buffer }
        return placed
    }
}
