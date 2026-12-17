"""Model size, inference latency per patch and peak GPU memory (no trained weights needed)."""
import time

import torch

from common import device
from config import IMAGE_SIZE
from networks import Detector
from stage2 import build_flows


@torch.no_grad()
def benchmark(args):
    dev = device()
    model = Detector(args.method).to(dev).eval()
    flows = [flow.eval() for flow in build_flows(model, args.method, dev)]
    images = [torch.zeros(args.batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, device=dev)
              for _ in range(2)]

    def run():
        decoder_inputs, flow_inputs = model.features(images)
        model.decoder(decoder_inputs)
        for flow, feature in zip(flows, flow_inputs):
            flow(feature)
        if dev.type == 'cuda':
            torch.cuda.synchronize()

    run()   # warm-up
    if dev.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    for _ in range(args.repeats):
        run()
    latency = 1000 * (time.time() - start) / (args.repeats * args.batch_size)

    size = sum(p.numel() * p.element_size() for m in [model, *flows] for p in [*m.parameters(), *m.buffers()])
    print(f'{args.method}: model size {size / 1024 ** 2:.2f} MB, latency {latency:.2f} ms/patch '
          f'(batch size {args.batch_size})')
    if dev.type == 'cuda':
        print(f'peak GPU memory {torch.cuda.max_memory_allocated() / 1024 ** 2:.0f} MB')
