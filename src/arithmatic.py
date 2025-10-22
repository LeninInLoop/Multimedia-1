import numpy as np, math
from decimal import Decimal, getcontext
from collections import Counter
from .helper import EntropyCodingHelper
from tqdm import tqdm

class ArithmeticCoding:
    @staticmethod
    def code(image: np.ndarray) -> (Decimal, dict, tuple, int):
        """
        Encodes an image using (simple) Arithmetic Coding.
        """
        print("\n--- Starting Arithmetic Coding ---")

        if image.ndim != 2:
            raise ValueError("Image must be grayscale")
        if image.size == 0:
            print("Image is empty.")
            return Decimal('0.0'), {}, (0, 0), 100

        image_shape = image.shape
        image_flattened = image.ravel()

        # 1. Get probabilities
        frequencies = dict(Counter(image_flattened).most_common())
        total_count = sum(frequencies.values())
        probabilities = {pixel: count / total_count for pixel, count in frequencies.items()}

        # 2. Get cumulative probability ranges as Decimals
        cum_prob_map = EntropyCodingHelper.get_cumulative_probabilities(probabilities)
        print("1. Calculated Cumulative Probabilities (Decimal).")

        # 3. Calculate and set required precision
        entropy, _ = EntropyCodingHelper.calculate_entropy_and_avg_length(probabilities, {})
        total_bits_needed = math.ceil(len(image_flattened) * entropy)
        precision = math.ceil(total_bits_needed * math.log10(2)) + 10
        getcontext().prec = precision
        print(f"   Calculated precision: {precision} decimal digits.")

        # 4. Perform encoding
        low = Decimal('0.0')
        high = Decimal('1.0')

        print("\n--- Encoding pixels ---")
        # --- [MODIFIED] ---
        # 2. Wrap the loop with tqdm
        for pixel in tqdm(image_flattened, desc="Encoding", unit="px"):
        # --- [END MODIFIED] ---
            py_pixel = pixel.item() if isinstance(pixel, np.generic) else pixel

            current_range = high - low
            pixel_low, pixel_high = cum_prob_map[py_pixel]

            # Narrow the range
            new_high = low + (current_range * pixel_high)
            new_low = low + (current_range * pixel_low)

            low = new_low
            high = new_high

        # 5. Final encoded value
        encoded_value = (low + high) / Decimal('2.0')

        print("\n2. Encoding complete.")
        print(f"   Final [low, high): [{low}, {high})")
        print(f"   Encoded value (first 40 digits): {str(encoded_value)[:40]}...")

        # --- [MODIFIED] ---
        # 6. Package results
        original_size_bits = len(image_flattened) * 8
        # total_bits_needed was already calculated as the compressed size

        return (
            encoded_value,
            probabilities,
            image_shape,
            precision,
            entropy,
            original_size_bits,
            total_bits_needed
        )
        # --- [END MODIFIED] ---

    @staticmethod
    def decode(
            encoded_value: Decimal,
            probabilities: dict,
            original_length: int,
            precision: int
    ) -> list:
        """
        Decodes a high-precision value from arithmetic coding.
        """
        getcontext().prec = precision
        print(f"\n   Decoder precision set to: {precision}")

        cdf_dict = EntropyCodingHelper.get_cumulative_probabilities(probabilities)
        print("1. Calculated CDF map for decoder.")

        low = Decimal(0)
        high = Decimal(1)
        decoded_pixels = []

        print("\n--- Decoding pixels ---")
        # --- [MODIFIED] ---
        # 3. Wrap the loop with tqdm
        for _ in tqdm(range(original_length), desc="Decoding", unit="px"):
        # --- [END MODIFIED] ---
            range_width = high - low
            scaled_val = (encoded_value - low) / range_width

            # Find which symbol's range this value falls into
            for symbol, (sym_low, sym_high) in cdf_dict.items():
                if sym_low <= scaled_val < sym_high:
                    decoded_pixels.append(symbol)
                    high = low + range_width * sym_high
                    low = low + range_width * sym_low
                    break
            else:
                print(f"Error: Could not find symbol for scaled value {scaled_val} at pixel {len(decoded_pixels)}")
                decoded_pixels.append(0)

        print("\n2. Decoding complete.")
        return decoded_pixels