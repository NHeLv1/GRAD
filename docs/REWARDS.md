# Reward services

All three training methods should use identical reward definitions and evaluation splits for a given comparison. Run inference services on loopback only (or in a private trusted cluster network with appropriate access controls). Do not expose model-serving ports to the public Internet.

## PickScore

The default model and processor are `yuvalkirstain/PickScore_v1` and `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`. Override with local snapshots using `PICKSCORE_MODEL_PATH` and `PICKSCORE_PROCESSOR_PATH`. The original normalized score is the scaled cosine similarity divided by 26. The service preserves lossless RGB transport, FP32 reward inference and batching across concurrent rank requests.

```bash
CUDA_VISIBLE_DEVICES=7 python -m flow_grpo.pickscore_remote
export PICKSCORE_SERVER_URL=http://127.0.0.1:18087
```

Without `PICKSCORE_SERVER_URL` the training process loads a scorer directly. Use the dedicated reward GPU for the seven-GPU comparison. The score on the conventional PickScore scale is the returned normalized score multiplied by 26.

## OCR

Install `requirements-ocr.txt` in a separate Python 3.10 environment. Obtain the English PP-OCRv3 detection and recognition inference models from PaddleOCR. For the original model layout, set `OCR_MODEL_DIR` to a directory containing `det/en/en_PP-OCRv3_det_infer/` and `rec/en/en_PP-OCRv3_rec_infer/`, each with its model files. The scorer uses character edit distance and the original target extraction logic.

```bash
export OCR_MODEL_DIR=/path/to/pp_ocr
OCR_WORKERS=8 python -m flow_grpo.ocr_remote
export OCR_SERVER_URL=http://127.0.0.1:18088
```

## GenEval

Use a separate environment with compatible open-mmlab GPU binaries. The deployed seven-GPU service used PyTorch 2.4, MMCV 2.2, MMDetection 3.3, OpenCLIP 2.31 and the Mask2Former Swin-S COCO detector, with CLIP ViT-L/14 OpenAI weights. An NVIDIA setup must select a compatible PyTorch/MMCV build; the historical MetaX-specific MMDetection version guard/installation is not automatically applied. The evaluator also handles the older MMDetection prediction format, but use the corresponding detector weights and config together.

Install `reward_service/requirements.txt` after installing the compatible framework. Obtain the official detector checkpoint from MMDetection's Mask2Former model zoo and use the associated config (`mask2former_swin-s-p4-w7-224_8xb2-lsj-50e_coco.py` for MMDetection 3.3). Set the model paths:

```bash
export GENEVAL_DETECTOR_CONFIG=/path/to/detector_config.py
export GENEVAL_DETECTOR_CKPT=/path/to/detector_checkpoint.pth
export CLIP_ARCH=ViT-L-14
export CLIP_PRETRAINED=openai
# Optional: export CLIP_CKPT_PATH=/path/to/ViT-L-14.pt
export GENEVAL_GPU_IDS=7
export GENEVAL_WORKERS_PER_GPU=4
cd reward_service
gunicorn -c gunicorn.conf.py 'app_geneval:create_app()'
```

In the training environment, `GENEVAL_SERVER_URL=http://127.0.0.1:18085`. The staged transport uses JSON and base64 JPEGs rather than the old serialized Python-object protocol; both the client and server must come from this repository. The detector, scoring logic and JPEG compression convention are retained. Start with one worker per GPU if memory is limited; four workers per GPU is the parallel configuration used in the project. If using an external local checkpoint, ensure it comes from a trusted source and has the correct license.
