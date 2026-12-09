#!/usr/bin/env python3
"""Compile and run the Markdown examples against this checkout's real 0.6 crates."""
import argparse
import json
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, help="Additional browser-generated Rust Markdown")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    scratch = Path(env.setdefault("TMPDIR", str(Path.home() / "tmp")))
    scratch.mkdir(parents=True, exist_ok=True)
    build = subprocess.run(
        [
            "cargo", "build", "--locked", "--workspace", "--lib",
            "--features", "zenpixels/image-025,zenpixels/imgref-1,zenpixels/hash,zenpixels-convert/rgb-08,zenpixels-convert/imgref-1,zenpixels-convert/bt2446a,zenpixels-convert/oklab,zenpixels-convert/hdr-transfers,zenpixels-convert/gainmap,zenpixels-convert/perceptual,zenpixels-convert/cms-moxcms,zenpixels-convert/cms-lcms,zenpixels-convert/icc-db",
            "--message-format=json-render-diagnostics",
        ],
        cwd=root, env=env, text=True, stdout=subprocess.PIPE, check=True,
    )
    libraries = {}
    dep_dirs = set()
    for line in build.stdout.splitlines():
        message = json.loads(line)
        if message.get("reason") == "compiler-message":
            print(message["message"].get("rendered", ""), end="", flush=True)
        if message.get("reason") == "compiler-artifact":
            for filename in message["filenames"]:
                path = Path(filename)
                dep_dirs.add(path.parent)
                if filename.endswith(".rlib"):
                    libraries[message["target"]["name"]] = path
    names = ("zenpixels", "zenpixels_convert", "rgb", "imgref", "image")
    missing = set(names) - libraries.keys()
    if missing:
        raise RuntimeError(f"Cargo did not report required libraries: {sorted(missing)}")
    externs = []
    for name in names:
        externs.extend(["--extern", f"{name}={libraries[name]}"])
    dep_flags = []
    for dep_dir in sorted(dep_dirs):
        dep_flags.extend(["-L", f"dependency={dep_dir}"])
    documents = [
        root / "docs/guide.md",
        root / "docs/types-and-relationships.md",
        root / "docs/speed-and-size.md",
        root / "docs/eli5.md",
        root / "README.md",
        root / "zenpixels-convert/README.md",
    ]
    if args.examples:
        documents.append(args.examples.resolve(strict=True))
    for document in documents:
        print(f"Checking Rust examples: {document}", flush=True)
        subprocess.run(
            [
                "rustdoc", "--edition=2024", "--test", str(document),
                "--test-args=--test-threads=2",
                *dep_flags,
                *externs,
            ],
            cwd=root, env=env, check=True,
        )


if __name__ == "__main__":
    main()
