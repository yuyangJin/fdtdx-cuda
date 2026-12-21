"""Guard the precision reference against accidental implementation drift."""
from pathlib import Path


def main() -> None:
    generator = Path(__file__).with_name("generate_original_fdtdx_case.py")
    text = generator.read_text()
    required = "from fdtdx.core.physics.curl import curl_E, curl_H"
    if required not in text:
        raise SystemExit("reference generator must import fdtdx original curl_E/curl_H")
    forbidden = ("curl_fast", "fdtdx_cuda", "fdtd_step_kernel", "src.cuda")
    found = [token for token in forbidden if token in text]
    if found:
        raise SystemExit(f"reference generator imports optimized implementation: {found}")
    if "JAX_PLATFORMS" not in text or '"cpu"' not in text:
        raise SystemExit("reference generator must pin JAX reference execution to CPU")
    print("precision_reference_policy_valid=True")


if __name__ == "__main__":
    main()
