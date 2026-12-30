"""Reference for Task 4: SAM 2.1 follows the two eggs through the video.

It gets one box per egg on frame 230 and nothing else. Only used to score src/track.py.
Output: results/cache/sam_video.npz, one label image (0, 1 = left egg, 2 = right egg) for
every sixth frame (memory), 256 px wide.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from transformers import Sam2VideoModel, Sam2VideoProcessor

ROOT = Path(__file__).resolve().parents[1]
MODEL = "facebook/sam2.1-hiera-small"
START, STOP, STEP = 230, 997, 6                            # the shot with the eggs
BOXES = [[48, 340, 228, 484], [234, 360, 402, 514]]        # raw egg (left), boiled egg (right)


@torch.no_grad()
def main():
    v = cv2.VideoCapture(str(ROOT / "data/video/egg_spin.mp4"))
    v.set(cv2.CAP_PROP_POS_FRAMES, START)
    frames = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for i in range(START, STOP) for f in [v.read()[1]] if (i - START) % STEP == 0]
    proc = Sam2VideoProcessor.from_pretrained(MODEL)
    model = Sam2VideoModel.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
    s = proc.init_video_session(video=frames, inference_device="cuda", video_storage_device="cpu",
                                processing_device="cpu", dtype=torch.bfloat16)
    proc.add_inputs_to_inference_session(s, frame_idx=0, obj_ids=[1, 2], input_boxes=[BOXES])
    model(inference_session=s, frame_idx=0)
    out = np.zeros((len(frames), 144, 256), np.uint8)
    for r in model.propagate_in_video_iterator(s):
        m = proc.post_process_masks([r.pred_masks.float().cpu()], original_sizes=[[144, 256]], binarize=False)[0][:, 0].numpy()
        print("frame", r.frame_idx, "of", len(frames), flush=True)
        out[r.frame_idx] = np.where(m.max(0) > 0, m.argmax(0) + 1, 0)
    np.savez_compressed(ROOT / "results/cache/sam_video.npz", label=out, frame=np.arange(START, STOP, STEP))


if __name__ == "__main__":
    main()
