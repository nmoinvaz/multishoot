"""Fail on a call of the platform's libm in the library (src/).

Clippy's disallowed_methods lint, configured by scripts/libm/clippy.toml (every f64 and f32 method that std forwards to
libm, and powi), lists the calls of the library build that cargo's arguments select, and each must match an entry of
scripts/libm/allowlist.toml, which carries its reason. Clippy resolves types and expands macros, so a call through a
trait's f64 implementation, a macro or an `f64::` path is found, and multidouble's own `DD::ln` is not. Only the
library is scanned, not the tests, which may compare against libm. Exits 1 naming each call outside the allowlist and
each entry that matches no call.

--control copies the crate to a scratch directory, plants four calls in a new module (a method, an `f64::` path, a
macro's expansion and powi) and exits 0 only if the scan fails on exactly those four.

python3 scripts/libm_scan.py [--control] [-- CARGO_ARGS ...]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONF = ROOT / "scripts" / "libm"
LINT = "clippy::disallowed_methods"

PLANT = """//! the libm scan's control: four calls it must find
macro_rules! planted_exp {
    ($x:expr) => {
        $x.exp()
    };
}
pub fn planted_method(x: f64) -> f64 {
    x.ln()
}
pub fn planted_path(x: f64) -> f64 {
    f64::atan2(x, 1.0)
}
pub fn planted_macro(x: f64) -> f64 {
    planted_exp!(x)
}
pub fn planted_powi(x: f64) -> f64 {
    x.powi(3)
}
"""
PLANTED = {("src/libm_plant.rs", m) for m in ("f64::ln", "f64::atan2", "f64::exp", "f64::powi")}


def target_dir():
    """a target directory of the scan's own, named by the configuration's hash, so that cargo never replays the
    diagnostics of a clippy run made without it or with another list"""
    h = hashlib.sha256((CONF / "clippy.toml").read_bytes()).hexdigest()[:12]
    return ROOT / "target" / f"libm-scan-{h}"


def scan(crate, prefix, cargo_args):
    """the calls clippy reports in the crate at `crate`, as (file, line, method, code) with file relative to the
    repository (`prefix` + the path within the crate's workspace)"""
    env = dict(os.environ, CLIPPY_CONF_DIR=str(CONF), CARGO_TARGET_DIR=str(target_dir()))
    cmd = ["cargo", "clippy", "--lib", "--message-format=json", *cargo_args, "--",
           "-A", "clippy::all", "-W", LINT]
    p = subprocess.run(cmd, cwd=crate, env=env, capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(p.stderr)
        raise SystemExit(f"libm_scan: clippy failed in {crate}")
    sites = set()
    for line in p.stdout.splitlines():
        if not line.startswith("{"):
            continue
        msg = json.loads(line)
        if msg.get("reason") != "compiler-message":
            continue
        m = msg["message"]
        if (m.get("code") or {}).get("code") != LINT:
            continue
        span = next(s for s in m["spans"] if s["is_primary"])
        # a call in a local macro's expansion is reported at the macro's own line
        code = span["text"][0]["text"].strip() if span["text"] else ""
        method = m["message"].split("`")[1]
        sites.add((prefix + span["file_name"].replace("\\", "/"), span["line_start"], method, code))
    return sites


def load_allow():
    data = tomllib.loads((CONF / "allowlist.toml").read_text())
    allow = data.get("allow", [])
    for a in allow:
        missing = {"file", "method", "code", "reason"} - set(a)
        if missing or not a["reason"].strip():
            raise SystemExit(f"libm_scan: allowlist entry {a} lacks {sorted(missing) or ['a reason']}")
    return allow


def judge(sites, allow):
    """(calls outside the allowlist, entries matching no call)"""
    used = [False] * len(allow)
    bad = []
    for s in sorted(sites):
        hit = [i for i, a in enumerate(allow) if (a["file"], a["method"], a["code"]) == (s[0], s[2], s[3])]
        for i in hit:
            used[i] = True
        if not hit:
            bad.append(s)
    stale = [a for a, u in zip(allow, used) if not u]
    return bad, stale


def report(bad, stale, what):
    for f, line, method, code in bad:
        print(f"{f}:{line}: {method} outside the allowlist: {code}")
    for a in stale:
        print(f"allowlist entry matches no call: {a['file']} {a['method']} {a['code']!r}")
    print(f"libm scan of {what}: {len(bad)} call(s) outside the allowlist, {len(stale)} stale entr(ies)")


def control(cargo_args):
    """the scan on a copy of the crate with the planted module: 0 if it fails on exactly the planted calls"""
    with tempfile.TemporaryDirectory(prefix="libm_scan_control_") as tmp:
        crate = Path(tmp) / "multishoot"
        crate.mkdir()
        for f in ("Cargo.toml", "Cargo.lock", "README.md"):
            shutil.copy2(ROOT / f, crate / f)
        # the manifest names the test and bench targets, so they come along, though only the library is checked
        for d in ("src", "tests", "benches", "examples"):
            if (ROOT / d).is_dir():
                shutil.copytree(ROOT / d, crate / d)
        (crate / "src" / "libm_plant.rs").write_text(PLANT)
        lib = crate / "src" / "lib.rs"
        lib.write_text(lib.read_text() + "\n#[doc(hidden)]\npub mod libm_plant;\n")
        bad, stale = judge(scan(crate, "", cargo_args), load_allow())
    report(bad, [], "the control's planted copy")
    found = {(f, m) for f, _, m, _ in bad}
    if found == PLANTED and len(bad) == len(PLANTED):
        print("control: the scan fails on exactly the four planted calls, as it must")
        return 0
    print(f"control FAILED: planted {sorted(PLANTED)}, the scan reported {sorted(found)}")
    return 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--control", action="store_true", help="plant four calls in a copy and require the scan to fail")
    ap.add_argument("cargo_args", nargs="*", help="after --: features, --target, ... for cargo clippy")
    a = ap.parse_args()
    if a.control:
        return control(a.cargo_args)
    bad, stale = judge(scan(ROOT, "", a.cargo_args), load_allow())
    report(bad, stale, "src")
    return 1 if bad or stale else 0


if __name__ == "__main__":
    sys.exit(main())
