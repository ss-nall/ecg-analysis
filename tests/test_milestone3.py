"""Milestone 3 tests: image correction, layout, leads, segmentation and tracing on a synthetic printed ECG."""
import cv2
import numpy as np
import pytest

from src.digitization.lead_detection import TEMPLATES
from src.digitization.reconstruction import digitize_image
from src.digitization.waveform_tracing import trace_box
from src.evaluation.digitization_metrics import trace_vs_signal
from src.preprocessing.image_cleaning import grid_period_px, load_image

PX = 8.0  # px per mm of the synthetic printout
FS = 500


def _signal(seed):
    """10 s, 12 leads: QRS-like spikes + T waves, a different shape per lead (mV)."""
    rng = np.random.default_rng(seed)
    t = np.arange(10 * FS) / FS
    out = np.zeros((len(t), 12))
    for j in range(12):
        a, tw = rng.uniform(0.5, 1.5) * rng.choice([-1, 1]), rng.uniform(0.1, 0.3)
        for beat in np.arange(0.3 + 0.05 * j, 10, 0.85):
            out[:, j] += a * np.exp(-((t - beat) / 0.02) ** 2) + tw * np.exp(-((t - beat - 0.25) / 0.05) ** 2)
    return out


def _render(sig):
    """3x4+1 printout at 25 mm/s, 10 mm/mV on a red grid, letter size, with calibration pulses."""
    w_mm, h_mm = 280, 216
    img = np.full((int(h_mm * PX), int(w_mm * PX), 3), 255, np.uint8)
    for mm in range(0, w_mm + 1):
        c = (150, 150, 255) if mm % 5 else (60, 60, 230)
        cv2.line(img, (int(mm * PX), 0), (int(mm * PX), img.shape[0]), c, 1)
    for mm in range(0, h_mm + 1):
        c = (150, 150, 255) if mm % 5 else (60, 60, 230)
        cv2.line(img, (0, int(mm * PX)), (img.shape[1], int(mm * PX)), c, 1)
    names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    x0_mm, base_mm = 20, [90, 125, 160, 195]
    for r, row in enumerate(TEMPLATES["3x4+1"]):
        y = base_mm[r] * PX
        pulse = np.array([[x0_mm - 7, base_mm[r]], [x0_mm - 7, base_mm[r] - 10], [x0_mm - 2, base_mm[r] - 10],
                          [x0_mm - 2, base_mm[r]]]) * PX
        cv2.polylines(img, [pulse.astype(np.int32)], False, (0, 0, 0), 2, cv2.LINE_AA)
        x_pulse_end = (x0_mm - 2) * PX
        for lead, t0, t1 in row:
            seg = sig[int(t0 * FS):int(t1 * FS), names.index(lead)]
            xs = x_pulse_end + (np.arange(len(seg)) / FS + t0) * 25 * PX  # t = 0 at the pulse's falling edge
            pts = np.stack([xs, y - (seg - seg[0]) * 10 * PX], 1)
            cv2.polylines(img, [pts.astype(np.int32)], False, (0, 0, 0), 2, cv2.LINE_AA)
    return img, x0_mm


@pytest.fixture(scope="module")
def printout():
    sig = _signal(0)
    img, _ = _render(sig)
    return sig, img


def test_grid_period_on_synthetic_grid(printout):
    _, img = printout
    period, score = grid_period_px(img)
    assert abs(period - 5 * PX) < 0.05 * 5 * PX and score > 0.1


@pytest.mark.parametrize("distort", ["none", "rotate", "perspective"])
def test_digitize_recovers_layout_leads_and_waveforms(printout, distort):
    sig, img = printout
    h, w = img.shape[:2]
    if distort == "rotate":
        img = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), 2.0, 1.0), (w, h), borderValue=(255,) * 3)
    elif distort == "perspective":  # photo of the sheet on a dark desk
        canvas = np.full((int(h * 1.3), int(w * 1.3), 3), (40, 60, 90), np.uint8)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.float32([[0.08 * w, 0.06 * h], [1.2 * w, 0.12 * h], [1.22 * w, 1.24 * h], [0.1 * w, 1.18 * h]])
        img = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), canvas.shape[1::-1], dst=canvas,
                                  borderMode=cv2.BORDER_TRANSPARENT)
    res = digitize_image(img)
    assert res["status"] == "ok", res["status"]
    assert res["layout"]["layout"] == "3x4+1" and abs(res["layout"]["row_length_mm"] - 250) < 5
    assert all(r["pulse"] and abs(r["pulse"]["height_mm"] - 10) < 1.5 for r in res["layout"]["rows"])
    names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    rs = []
    for b in res["leads"]:
        speed = (b["x1"] - b["x0"]) / 10 / (b["t1_s"] - b["t0_s"])
        rs.append(trace_vs_signal(b["time_mm"], b["amp_mm"], sig[:, names.index(b["lead"])], FS, b["t0_s"], speed)["r"])
    assert len(rs) == 13 and np.median(rs) > 0.9, np.round(rs, 2)


def test_trace_keeps_spike_peak():
    """A one-column-wide 12 mm spike drawn 3 px thick must keep its full height (no zigzag, no clipping)."""
    m = np.zeros((300, 200), bool)
    m[148:152, :] = True               # baseline at y=150
    for x in range(98, 101):           # thick vertical stroke up to y=30
        m[30:152, x] = True
    box = {"x0": 0, "x1": 200, "y": 150, "y0": 0, "y1": 300}
    t = trace_box(m, box, px_per_mm=10, edge_mm=0)
    assert abs(t["amp_mm"].max() - 12) < 0.5 and np.all(np.diff(t["time_mm"]) >= 0)


def test_load_image_rejects_missing(tmp_path):
    with pytest.raises(ValueError):
        load_image(tmp_path / "nope.png")


def test_printed_view_keeps_what_a_3x4_page_shows():
    import numpy as np
    from src.digitization.lead_detection import printed_view
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    v = printed_view(np.ones((5000, 12)), 500, leads)
    seconds = (~np.isnan(v)).sum(0) / 500
    assert seconds[1] == 10 and all(seconds[i] == 2.5 for i in range(12) if i != 1)  # II: rhythm strip
    assert np.isnan(v[:2500, 6]).all() and not np.isnan(v[2500:3750, 6]).any()     # V1: third column
