import argparse
import json
from pathlib import Path
import subprocess

from .assets import setup
from .bench import format_report, run_benchmark
from .context_check import context_check
from .server import LocalServer, launch


DEFAULT_ASSETS = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description='Serve and check a local Qwen4 model.')
    commands = parser.add_subparsers(dest='command', required=True)

    install = commands.add_parser('setup', help='Download and verify the CUDA runtime and GGUF shards')
    install.add_argument('--assets', type=Path, default=DEFAULT_ASSETS)
    install.add_argument('--mtp', action='store_true', help='Also download the Q4_0 MTP draft GGUF')
    install.add_argument('--verify', action='store_true',
                         help='Recompute SHA-256 checksums even when a cached result matches')

    serve = commands.add_parser('serve', help='Start the loopback chat server')
    serve.add_argument('--assets', type=Path, default=DEFAULT_ASSETS)
    serve.add_argument('--context', type=int, default=16384)
    serve.add_argument('--gpu-layers', default='auto')
    serve.add_argument('--cpu-expert-layers', type=int,
                       help='Keep the first N layers of MoE experts on CPU (default: all)')
    serve.add_argument('--batch-size', type=int, default=256,
                       help='Maximum logical batch size in tokens (default: 256)')
    serve.add_argument('--microbatch-size', type=int, default=128,
                       help='Maximum physical batch size in tokens (default: 128)')
    serve.add_argument('--threads', type=int, default=6,
                       help='CPU threads for generation and prompt processing (default: 6)')
    serve.add_argument('--mtp', action='store_true', help='Enable Qwen4 multi-token prediction')

    check = commands.add_parser('context-check', help='Run a four-turn recall check')
    bench = commands.add_parser('bench', help='Measure tok/s, TTFT, VRAM, and tool calling')
    bench.add_argument('--runs', type=int, default=3, help='Number of timed runs (default: 3)')
    bench.add_argument('--warmup', type=int, default=1, help='Number of warmup runs (default: 1)')
    bench.add_argument('--max-tokens', type=int, default=256, help='Max tokens per run (default: 256)')
    bench.add_argument('--skip-tool-check', action='store_true',
                       help='Skip the OpenAI tool-calling smoke check')
    bench.add_argument('--json', action='store_true', dest='as_json',
                       help='Print raw JSON metrics instead of a formatted table')

    for command in (serve, check, bench):
        command.add_argument('--port', type=int, default=8080)
        command.add_argument('--model', default='qwen4')
    args = parser.parse_args()

    try:
        if args.command == 'setup':
            setup(args.assets.resolve(), mtp=args.mtp, verify=args.verify)
        elif args.command == 'serve':
            launch(args.assets.resolve(), args.context, args.port, args.gpu_layers, args.model,
                   cpu_expert_layers=args.cpu_expert_layers, batch_size=args.batch_size,
                   microbatch_size=args.microbatch_size, threads=args.threads, mtp=args.mtp)
        elif args.command == 'bench':
            report = run_benchmark(
                LocalServer(args.port, args.model),
                runs=args.runs,
                warmup=args.warmup,
                max_tokens=args.max_tokens,
                skip_tool_check=args.skip_tool_check,
            )
            print(json.dumps(report, indent=2) if args.as_json else format_report(report))
        else:
            context_check(LocalServer(args.port, args.model))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
