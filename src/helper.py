from decimal import Decimal
from collections import Counter
import numpy as np, os, docx, json
from PIL import Image

class EntropyCodingHelper:
    @staticmethod
    def calculate_text_entropy(text: str) -> float:
        total_chars = len(text)
        char_counts = Counter(text)
        entropy = 0.0

        for char, count in char_counts.items():
            probability = count / total_chars
            if probability > 0:  # Avoid log2(0)
                entropy -= probability * np.log2(probability)
        return entropy

    @staticmethod
    def calculate_image_entropy(image: np.ndarray) -> float:
        counts = 0
        if image.ndim == 2:
            counts = np.bincount(image.ravel(), minlength=256)

        elif image.ndim == 3:
            pixels = image.reshape(-1, 3)
            unique_pixels, counts = np.unique(pixels, axis=0, return_counts=True)

        counts_gt_zero = counts[counts > 0]
        probabilities = counts_gt_zero / counts_gt_zero.sum()

        return -np.sum(probabilities * np.log2(probabilities))

    @staticmethod
    def calculate_entropy_and_avg_length(probabilities: dict, code_map: dict) -> (float, float):
        entropy = 0.0
        for prob in probabilities.values():
            if prob > 0: # Avoid log(0)
                entropy -= prob * np.log2(prob)

        if code_map is None or code_map == {}:
            return entropy, 0.0

        avg_length = 0.0
        for pixel, prob in probabilities.items():
            if prob > 0:
                if pixel in code_map:
                    avg_length += prob * len(code_map[pixel])
                else:
                    print(f"Warning: Pixel {pixel} not in code_map.")

        return entropy, avg_length

    @staticmethod
    def get_cumulative_probabilities(probabilities: dict) -> dict:
        prob_decimal = {
            (p.item() if isinstance(p, np.generic) else p): Decimal(str(prob))
            for p, prob in probabilities.items()
        }

        sorted_symbols = sorted(prob_decimal.keys())

        cdf_dict = {}
        low = Decimal(0)
        for symbol in sorted_symbols:
            prob = prob_decimal[symbol]
            cdf_dict[symbol] = (low, low + prob)
            low += prob

        return cdf_dict

    @staticmethod
    def save_encoded_data(filepath: str, data: dict) -> None:
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"\nSuccessfully saved encoded data and metrics to: {filepath}")

class ImageHelper:
    @staticmethod
    def load_image(image_path: str) -> np.ndarray:
        if not os.path.isfile(image_path):
            raise FileNotFoundError
        return np.array(Image.open(image_path))

    @staticmethod
    def save_image(image_path: str, image: np.ndarray) -> None:
        return Image.fromarray(image).save(image_path)

    @staticmethod
    def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
        return np.array(Image.fromarray(image).convert('L'))

    @staticmethod
    def resize_image(image: np.ndarray, new_size: tuple[int, int]) -> np.ndarray:
        return np.array(Image.fromarray(image).resize(new_size))

    @staticmethod
    def print_matrix(matrix: np.ndarray) -> None:
        rows = []
        for row in matrix:
            formatted_elems = [str(int(x)) for x in row]
            formatted_row = " ".join(formatted_elems)
            rows.append(f"| {formatted_row} |")

        print("\n".join(rows))
        return

class DocxHelper:
    @staticmethod
    def load_docx_file(filepath: str) -> str:
        full_text_list = []
        doc = docx.Document(filepath)

        for para in doc.paragraphs:
            full_text_list.append(para.text)

        return "\n".join(full_text_list)