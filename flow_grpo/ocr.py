from paddleocr import PaddleOCR
import numpy as np
from Levenshtein import distance
from typing import List, Union
from PIL import Image
import os

class OcrScorer:
    def __init__(self, use_gpu: bool = False, model_dir: str = None,
                 cpu_threads: int = 2, strict: bool = False):
        """
        OCR reward calculator
        :param use_gpu: Whether to use GPU acceleration for PaddleOCR
        :param model_dir: Local directory path containing PaddleOCR models.
                         If None, uses OCR_MODEL_DIR or the standard PaddleOCR cache.
                         Expected structure: model_dir/det/en/en_PP-OCRv3_det_infer/ and model_dir/rec/en/en_PP-OCRv3_rec_infer/
        """
        self.strict = strict
        if model_dir is None:
            model_dir = os.environ.get("OCR_MODEL_DIR")

        # 如果提供了本地模型目录，使用本地模型路径
        if model_dir:
            # 构建检测和识别模型的路径
            det_model_dir = os.path.join(model_dir, "det", "en", "en_PP-OCRv3_det_infer")
            rec_model_dir = os.path.join(model_dir, "rec", "en", "en_PP-OCRv3_rec_infer")
            
            # 检查模型文件是否存在
            det_model_file = os.path.join(det_model_dir, "inference.pdmodel")
            rec_model_file = os.path.join(rec_model_dir, "inference.pdmodel")
            
            if not os.path.exists(det_model_file):
                raise FileNotFoundError(
                    f"检测模型文件未找到: {det_model_file}\n"
                    f"请确保模型文件已正确放置在指定目录中。"
                )
            if not os.path.exists(rec_model_file):
                raise FileNotFoundError(
                    f"识别模型文件未找到: {rec_model_file}\n"
                    f"请确保模型文件已正确放置在指定目录中。"
                )
            
            # 创建PaddleOCR参数，禁用分类模型
            ocr_kwargs = {
                "use_angle_cls": False,
                "lang": "en",
                "use_gpu": use_gpu,
                "show_log": False,
                "cpu_threads": cpu_threads,
                "det_model_dir": det_model_dir,
                "rec_model_dir": rec_model_dir,
            }
            
            # 设置分类模型目录，防止PaddleOCR尝试下载
            # 即使use_angle_cls=False，PaddleOCR仍然会尝试下载分类模型
            cls_model_dir = os.path.join(model_dir, "cls", "ch_ppocr_mobile_v2.0_cls_infer")
            # 确保目录和必要的文件存在
            os.makedirs(cls_model_dir, exist_ok=True)
            # 创建占位文件，让PaddleOCR认为模型已存在
            cls_model_file = os.path.join(cls_model_dir, "inference.pdmodel")
            cls_params_file = os.path.join(cls_model_dir, "inference.pdiparams")
            if not os.path.exists(cls_model_file):
                open(cls_model_file, 'a').close()
            if not os.path.exists(cls_params_file):
                open(cls_params_file, 'a').close()
            ocr_kwargs["cls_model_dir"] = cls_model_dir
            
            self.ocr = PaddleOCR(**ocr_kwargs)
        else:
            # 尝试使用默认路径（如果模型已存在）
            # 默认路径通常是 ~/.paddleocr/whl/
            default_det_path = os.path.expanduser("~/.paddleocr/whl/det/en/en_PP-OCRv3_det_infer")
            default_rec_path = os.path.expanduser("~/.paddleocr/whl/rec/en/en_PP-OCRv3_rec_infer")
            
            # 检查默认路径是否存在模型文件
            if os.path.exists(default_det_path) and os.path.exists(default_rec_path):
                # 检查是否有实际的模型文件
                det_model_file = os.path.join(default_det_path, "inference.pdmodel")
                rec_model_file = os.path.join(default_rec_path, "inference.pdmodel")
                
                if os.path.exists(det_model_file) and os.path.exists(rec_model_file):
                    ocr_kwargs = {
                        "use_angle_cls": False,
                        "lang": "en",
                        "use_gpu": use_gpu,
                        "show_log": False,
                        "det_model_dir": default_det_path,
                        "rec_model_dir": default_rec_path,
                    }
                    
                    # 处理分类模型
                    default_cls_path = os.path.expanduser("~/.paddleocr/whl/cls/ch_ppocr_mobile_v2.0_cls_infer")
                    os.makedirs(default_cls_path, exist_ok=True)
                    # 创建占位文件，让PaddleOCR认为模型已存在
                    cls_model_file = os.path.join(default_cls_path, "inference.pdmodel")
                    cls_params_file = os.path.join(default_cls_path, "inference.pdiparams")
                    if not os.path.exists(cls_model_file):
                        open(cls_model_file, 'a').close()
                    if not os.path.exists(cls_params_file):
                        open(cls_params_file, 'a').close()
                    ocr_kwargs["cls_model_dir"] = default_cls_path
                    
                    self.ocr = PaddleOCR(**ocr_kwargs)
                else:
                    raise FileNotFoundError(
                        f"模型文件未找到。请将PaddleOCR模型文件放置在以下位置：\n"
                        f"检测模型: {det_model_file}\n"
                        f"识别模型: {rec_model_file}\n"
                        f"或者使用 model_dir 参数指定包含模型的目录路径。"
                    )
            else:
                raise FileNotFoundError(
                    f"未找到本地模型文件。由于无法联网，请手动下载PaddleOCR模型并放置在：\n"
                    f"检测模型目录: {default_det_path}\n"
                    f"识别模型目录: {default_rec_path}\n"
                    f"或者使用 model_dir 参数指定包含模型的目录路径。\n"
                    f"模型下载地址: https://paddleocr.bj.bcebos.com/PP-OCRv3/english/"
                )

    def __call__(self, 
                images: Union[List[Image.Image], List[np.ndarray]], 
                prompts: List[str]) -> List[float]:
        """
        Calculate OCR reward
        :param images: List of input images (PIL or numpy format)
        :param prompts: Corresponding target text list
        :return: Reward list (CPU)
        """
        prompts = [prompt.split('"')[1] for prompt in prompts]
        rewards = []
        # Ensure input lengths are consistent
        assert len(images) == len(prompts), "Images and prompts must have the same length"
        for img, prompt in zip(images, prompts):
            # Convert image format
            if isinstance(img, Image.Image):
                img = np.array(img)
            
            try:
                # OCR recognition
                result = self.ocr.ocr(img, cls=False)
                # Extract recognized text (handle possible multi-line results)
                recognized_text = ''.join([res[1][0] if res[1][1] > 0 else '' for res in result[0]]) if result[0] else ''
                
                recognized_text = recognized_text.replace(' ', '').lower()
                prompt = prompt.replace(' ', '').lower()
                if prompt in recognized_text:
                    dist = 0
                else:
                    dist = distance(recognized_text, prompt)
                # Recognized many unrelated characters, only add one character penalty
                if dist > len(prompt):
                    dist = len(prompt)
                
            except Exception as e:
                if self.strict:
                    raise RuntimeError("OCR inference failed") from e
                # Error handling (e.g., OCR parsing failure)
                print(f"OCR processing failed: {str(e)}")
                dist = len(prompt)  # Maximum penalty
            reward = 1-dist/(len(prompt))
            rewards.append(reward)

        return rewards

if __name__ == "__main__":
    example_image_path = "media_images_eval_images_499_ef42de47b8ec98892954.jpg"
    example_image = Image.open(example_image_path)
    example_prompt = 'New York Skyline with "Hello World" written with fireworks on the sky'
    # Instantiate scorer
    scorer = OcrScorer(use_gpu=False)

    # Call scorer and print result
    reward = scorer([example_image], [example_prompt])
    print(f"OCR Reward: {reward}")
