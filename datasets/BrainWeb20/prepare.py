"""BrainWeb's 20 normal anatomical models: one folder a pair of two of the 20 simulated brains, from the BrainWeb
download CGI (no account; the name and e-mail fields of its form are optional and left empty), each file checked
against the SHA-256 pinned.

    python prepare.py --pool OUT           one empty folder for every case the provider holds
    python prepare.py RAW OUT [CASE ...]   the cases named, by default the descriptor's test and development cases

Pairs: the 20 subjects in the order of sha256("2026:BrainWeb20:subjects:<subject>"), taken two by two, the first fixed:
<fixed>__<moving> (subject04__subject18). For each subject two files are fetched into RAW, raw and gzip-compressed:
the simulated T1 (subject<NN>_t1w, SFLASH, TR 22 ms, TE 9.2 ms, flip angle 30 degrees, 1 mm, 256 x 256 x 181, 12-bit
little-endian) and the discrete model (subject<NN>_crisp, one class a voxel at 0.5 mm, 362 x 434 x 362). The page's
MINC header gives both grids, in MNI stereotaxic (RAS) millimetres, written here in ITK's LPS frame. In each folder:

- fixed.nii.gz, moving.nii.gz: the T1 as delivered, 16-bit integers;
- fixed_labels.nii.gz, moving_labels.nii.gz: on the T1's grid, the class that fills most of each 1 mm voxel. A 1 mm
  voxel's centre is a 0.5 mm voxel's centre, so each class's share is its count in the 0.5 mm voxels about it, weighted
  1/4, 1/2, 1/4 along each axis; 0 outside the model's box.

Needs SimpleITK, numpy, scipy and requests.
"""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import convolve1d

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fetch import _session

CGI = "https://brainweb.bic.mni.mcgill.ca/cgi/brainweb1"
SHA256 = {  # subject: (t1w raw short gz, crisp raw byte gz)
    "04": ("d5691d146c44663f6d3d75905335fc18cd4bddbc612f9812b4ba90425e4925a3", "0f2cf57c6e9ac467a657d9b404b8a5f67887e497deaf579eabcdcc9db43ca94f"),
    "05": ("d93ae2a9b65d2e96bb58730937898bb64de7144a6fa33dbd6273ff11798242fe", "5ab77d9d51e9e6768a158a436c2f76442f5ddfb6721307c010ed8f9bffcc4c66"),
    "06": ("24a317ba0ce1c7d9c3cd5f4ed76d2270ca9a57beb88b7e251eb58647f72f48e4", "c6b38a507fe33d0575273db485d3ea46196ef885e6ebdfea19a2fd05350614a6"),
    "18": ("e781795c252a9d82e7884f76d06e4eb1d2a13b77b4dddb1bb000df14256c7839", "b63b499a7d2acb483d9095b6b6a53fc58917cab7f4e71018cad295a60098fa59"),
    "20": ("ad1f0b2b303bd9e61931727922fbc7d790f28ebf51d39e4adad08b6da97d4580", "acfba19a8f37c87c19774ea3d85c40a73a0160ca00a5fb5754fbcba81034cd7c"),
    "38": ("f4ea7f564df5e16e00326977c6eef3a902a3f8d4eba4d26d682accbab3fee1ba", "aa1f5a7b684763010856c2a931c11e126ad9082b878d79e7b508b4be7cce3312"),
    "41": ("defb8402c813a194e53a069110a0abfcc090c2fc5210ed96dc33bed447396504", "02bc855d122e26cb065b81b4334041935363662da2d0fcf7e493adc4123d4cea"),
    "42": ("33f816dee07fabc317f8950d15fa11a4f00cd1db455901e1e33bbb03ac27b90f", "d1e239284a23d5da81a29612722be723e4a012091f8dabc65cf950ec911860c9"),
    "43": ("232e4bcacd55df978400434a4190a3921dd993bef8ca1c2c84414ca538fac7b5", "500421f046ee6ad5dd9a5bdc9c61d85954091e5e5003074d1cf3175a0bce81c5"),
    "44": ("301e18468f0e63e2554de9fe41e9e037360185648c98a55bcb86cb0d1656f2c9", "1c7772e64ab4ce27ee197a605475844ef60cceb82dc190951f114b7c99b3e483"),
    "45": ("0c32d5628227018d166b37da1941a57123cde814089a2f442f70c42dd735d769", "9c688da4e7e7608c8601aeb8c36a149e85a5ffd609546b0d99a2ed180a3f442e"),
    "46": ("f2236c2eab1e8aa028512dc85a1e91f2e683f8e6ae0edc74053c31019bf6a986", "8448797ff40440c3377f0897265b4af8132c6ac252edf9e990b71846336d71b5"),
    "47": ("7346e490ab0dcf5f6e9b933b19b46a1c0831df12279b9d750739ab295d3788d5", "2226970c8c08f0608e01b67d1d1499ac940b20220b82936302c31c0aedb9bf9b"),
    "48": ("053ed15a0b146c796fd0fdb981f76f47fa34192b2ac8ae69febe69d72e91d2f8", "96e1a28dc7cb1f50b1b1d5258f9ab2b5fb5479307659feb3188b8aca295e3b3d"),
    "49": ("e72c0bf302289ff2e83b2911e96c5e7fa37ac0f5e53f061525a17bbb6719f0fd", "b18df340b81106d2f421c66452b6eedcd88c36944548fb8c8bfafb4aee562785"),
    "50": ("cb821e2aacb02e83098e2c20cb24a142548355fafd3136a8cca774f26116afec", "b189816d4ef0a0a5fe91bd7f85d2e078a7a86df7c2c4a021642d28df81fe3af2"),
    "51": ("145c3b8705d694fecf1ea414e8b65369480c16c5dd284457b8fd8c632155bbd8", "5b03edb2a8fb8f5c7e39feafab381b3e5b467023049dae91e92241c977d737e4"),
    "52": ("636340c9c3e8a3e86f3fe17e0e1c9cbbe82f4b7f478d9fb1ae5e32981cd631cb", "f5b4bd26220e0cbc477c07fca4b62c16909b625db3507a9dbfaae8f0aa8df678"),
    "53": ("cea145e5f2345dbc738b971a20df9ace7596e0eca7ccead4d9e4904804dd6670", "97c165405d2df2a7720b8ae46e220852785f68a0e7100e2ae7d59ea4813ab542"),
    "54": ("4953284444aab625bb929c9ad1d538a9464d0e77f8ac4a3df4be386ad71ed0e3", "98fba3b03a9e452f1e0970a07606d13537365efa1247d21c19f21e06cf22c147"),
}
# (file kind, format, numpy type, shape z y x, step mm, start x y z in MNI RAS mm): the CGI page's MINC header
T1 = ("t1w", "raw_short", "<i2", (181, 256, 256), 1.0, (-127.75, -145.75, -72.25))
CRISP = ("crisp", "raw_byte", "u1", (362, 434, 362), 0.5, (-90.25, -126.25, -72.25))
HERE = Path(__file__).resolve().parent


def fetch(raw: Path, subject: str, kind: tuple) -> np.ndarray:
    path = raw / f"subject{subject}_{kind[0]}.{kind[1]}.gz"
    if not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        form = {"do_download_alias": f"subject{subject}_{kind[0]}", "format_value": kind[1], "zip_value": "gnuzip",
                "who_name": "", "who_institution": "", "who_email": "", "download_for_real": "[Start download!]"}
        reply = _session().post(CGI, data=form, timeout=600)
        reply.raise_for_status()
        path.with_suffix(".part").write_bytes(reply.content)
        path.with_suffix(".part").rename(path)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256[subject][kind is CRISP]:
        raise SystemExit(f"{path.name}: not the file pinned")
    return np.frombuffer(gzip.decompress(data), kind[2]).reshape(kind[3])


def image(array: np.ndarray, kind: tuple) -> sitk.Image:
    out = sitk.GetImageFromArray(array)
    out.SetSpacing([kind[4]] * 3)
    out.SetOrigin([-kind[5][0], -kind[5][1], kind[5][2]])  # RAS to LPS
    out.SetDirection([-1, 0, 0, 0, -1, 0, 0, 0, 1])
    return out


def labels(crisp: np.ndarray, t1: sitk.Image) -> sitk.Image:
    """The class filling most of each 1 mm voxel, on the T1's grid."""
    model = image(crisp, CRISP)
    start = np.rint(model.TransformPhysicalPointToContinuousIndex(t1.GetOrigin())).astype(int)[::-1]  # z y x, may be negative
    best, share = np.zeros(T1[3], np.uint8), np.zeros(T1[3], np.float32)  # 0 outside the model's box
    for c in range(int(crisp.max()) + 1):
        weight = (crisp == c).astype(np.float32)
        for axis in range(3):
            weight = convolve1d(weight, [0.25, 0.5, 0.25], axis=axis, mode="constant")
        index = [start[a] + 2 * np.arange(T1[3][a]) for a in range(3)]
        inside = [(i >= 0) & (i < crisp.shape[a]) for a, i in enumerate(index)]
        sampled = np.zeros(T1[3], np.float32)
        sampled[np.ix_(*inside)] = weight[np.ix_(*[i[k] for i, k in zip(index, inside)])]
        better = sampled > share
        best[better], share[better] = c, sampled[better]
    return image(best, T1)


def subjects() -> list[str]:
    return sorted(SHA256, key=lambda s: hashlib.sha256(f"2026:BrainWeb20:subjects:subject{s}".encode()).hexdigest())


def prepare(raw: Path, out: Path, names: list[str]) -> None:
    for name in names:
        folder = out / name
        folder.mkdir(parents=True, exist_ok=True)
        for side, subject in zip(("fixed", "moving"), name.split("__")):
            s = subject.removeprefix("subject")
            t1 = image(fetch(raw, s, T1), T1)
            sitk.WriteImage(t1, str(folder / f"{side}.nii.gz"), True)
            sitk.WriteImage(labels(fetch(raw, s, CRISP), t1), str(folder / f"{side}_labels.nii.gz"), True)
        print(name, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--pool":
        order = subjects()
        for a, b in zip(order[0::2], order[1::2]):
            (Path(sys.argv[2]) / f"subject{a}__subject{b}").mkdir(parents=True, exist_ok=True)
    else:
        info = json.loads((HERE / "dataset.json").read_text())
        prepare(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] or info["cases"] + info["development"])
