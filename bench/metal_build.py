"""Build the pinned Egg FIELD driver with a local Darcy Metal sparse product."""

import argparse
import json
import platform
import subprocess
from pathlib import Path

from egg_driver import REV, ROOT, sha, sources

# Keep the original M1 Pro experiment reproducible from the saved local snapshot.
# Fresh builds read only the reviewed files from Darcy's merged Metal commit.
METAL_REV = "8974998ce292f783f6f8cee9b67fea80a2da0022"
SNAPSHOT = {
    "Cargo.toml": "7322303ecffce3e5996e38ad5dfdba0e31344dc8bf2165394ebb184b39b5b9da",
    "build.rs": "5ddbdeb4f5f25b502eb7a30a10eef49f0a733626a0386dc6ee90a0bb001f9bec",
    "src/linear.rs": "7049a833ea82de8bfbb9e81106ce1b5f4fed0bf6573d17d0468e8d320246ba10",
    "src/metal.rs": "e953f4e05290f62a927f555587a6377ead59eab8a0c0d5560005c4741e59a487",
    "metal/blocks.metal": "5be1cb4132f801d29bb797aa3fe64ab45426b57376d3cca659826659a9a0a46e",
    "metal/driver.m": "82a9f885be47650ef2a8d97bfc7afa727a200ab0aa0f9c6b2fe60863724843a5",
}
OVERLAY = {
    **SNAPSHOT,
    "build.rs": "6f329a6a402a9a254208f96780b556601d2e7092063c1003f0848aa4e415168b",
    "src/linear.rs": "2aef976a514de393497f353f1c7eb3e5856f1a2b7e9e4546a2c012d7cc60480f",
    "src/metal.rs": "9be988c89358b65e59907b3ffe9cfcefbde1d188749808d2c9ded1949c6467f2",
    "metal/driver.m": "3c7e1debccfeb0214e18c8b6f0c935d8d2255ce9b70b99b35a58dd2b8ce0f72f",
}
BUILD = ROOT / "target/egg-metal"
EXE = BUILD / "target/release/egg-batch"
CFG = '#[cfg(all(feature = "metal", target_os = "macos"))]'


def field_sources(darcy, overlay):
    files = sources(darcy)
    for fixture in ("tests/aquifer.DATA", "tests/small.DATA"):
        files[fixture] = subprocess.check_output(["git", "-C", darcy, "show", f"{REV}:{fixture}"])
    metal = {}
    for name in OVERLAY:
        metal[name] = (
            (overlay / name).read_bytes()
            if overlay is not None
            else subprocess.check_output(["git", "-C", darcy, "show", f"{METAL_REV}:{name}"])
        )
    digests = {k: sha(v) for k, v in metal.items()}
    if digests not in (OVERLAY, SNAPSHOT):
        raise ValueError("unrecognized Darcy Metal source snapshot")
    files.update(metal)

    def insert(file, anchor, addition):
        text = files[file].decode()
        if text.count(anchor) != 1:
            raise ValueError(f"unexpected {file} build anchor")
        files[file] = text.replace(anchor, addition).encode()

    insert("src/lib.rs", "mod linear;", f"mod linear;\n{CFG}\nmod metal;")
    insert(
        "src/model.rs",
        "pub struct Stats {",
        f"""pub struct Stats {{
    {CFG}
    pub metal_products: usize,
    {CFG}
    pub metal_retries: usize,""",
    )
    insert(
        "src/model.rs",
        "    let mut m = Model::new(d)?;",
        f"""    let mut m = Model::new(d)?;
    {CFG}
    {{
        m.sys.metal = Some(crate::metal::Product::new(&m.sys.row, &m.sys.col)?);
    }}""",
    )
    insert(
        "src/model.rs",
        "                m.stats.rejected += 1;",
        f"""                {CFG}
                if m.sys.metal.as_ref().is_some_and(|p| p.failed) {{
                    return Err("Metal dispatch failed".into());
                }}
                m.stats.rejected += 1;""",
    )
    insert(
        "src/model.rs",
        "    Ok(m.stats)",
        f"""    {CFG}
    {{
        let p = m.sys.metal.as_ref().ok_or("missing Metal product")?;
        m.stats.metal_products = p.products;
        m.stats.metal_retries = p.retries;
    }}
    Ok(m.stats)""",
    )
    insert(
        "src/output.rs",
        '    let extra = "";',
        """    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    let extra = "";
    #[cfg(all(feature = "metal", target_os = "macos", not(feature = "cuda")))]
    let extra = format!(
        r#","metal_products":{},"metal_retries":{}"#,
        stats.metal_products, stats.metal_retries
    );""",
    )
    return files


def build(darcy, overlay):
    if platform.system() != "Darwin":
        raise ValueError("macOS required for Metal")
    files = field_sources(darcy, overlay)
    for k, v in files.items():
        f = BUILD / k
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists() or f.read_bytes() != v:
            f.write_bytes(v)
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--release",
            "--offline",
            "--features",
            "metal",
            "--bin",
            "egg-batch",
        ],
        cwd=BUILD,
        check=True,
    )
    manifest = dict(
        darcy=REV,
        overlay={k: sha(files[k]) for k in OVERLAY},
        source=sha(
            b"".join(
                k.encode() + b"\0" + files[k] for k in sorted(files) if not k.startswith("tests/")
            )
        ),
        binary=sha(EXE.read_bytes()),
        os=platform.mac_ver()[0],
        arch=platform.machine(),
        rust=subprocess.check_output(["rustc", "--version"], cwd=BUILD, text=True).strip(),
    )
    (BUILD / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(EXE, manifest["binary"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--darcy", type=Path, default=ROOT.parent / "darcy")
    parser.add_argument(
        "--overlay", type=Path, help="use a previously verified local source snapshot"
    )
    args = parser.parse_args()
    build(args.darcy, args.overlay)
