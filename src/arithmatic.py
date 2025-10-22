import numpy as np
from decimal import Decimal, getcontext
from collections import Counter
from .helper import EntropyCodingHelper
import math
from tqdm import tqdm
import bisect  # <-- Import the bisect library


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

        return encoded_value, probabilities, image_shape, precision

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

        # --- [MODIFIED] ---
        # Create a sorted list of (low_bound, symbol) for binary search
        # This is the main optimization
        cdf_list = sorted(
            [(sym_low, symbol) for symbol, (sym_low, sym_high) in cdf_dict.items()]
        )
        # Separate the keys (low bounds) and values (symbols)
        search_keys = [item[0] for item in cdf_list]
        search_symbols = [item[1] for item in cdf_list]
        # --- [END MODIFIED] ---

        low = Decimal(0)
        high = Decimal(1)
        decoded_pixels = []

        print("\n--- Decoding pixels ---")
        # --- [MODIFIED] ---
        # 3. Wrap the loop with tqdm
        for _ in tqdm(range(original_length), desc="Decoding", unit="px"):
            range_width = high - low
            scaled_val = (encoded_value - low) / range_width

            # --- [MODIFIED] ---
            # Use binary search (bisect_right) to find the symbol
            # This is much faster than the old 'for symbol...' loop
            # We find the index of the *rightmost* 'low_bound' that is <= scaled_val
            index = bisect.bisect_right(search_keys, scaled_val) - 1
            symbol = search_symbols[index]

            # Now get the high/low bounds for that *one* symbol
            (sym_low, sym_high) = cdf_dict[symbol]

            decoded_pixels.append(symbol)
            high = low + range_width * sym_high
            low = low + range_width * sym_low
            # --- [END MODIFIED] ---

        print("\n2. Decoding complete.")
        return decoded_pixels