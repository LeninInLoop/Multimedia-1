import numpy as np, math
from decimal import Decimal, getcontext
from collections import Counter
from .helper import EntropyCodingHelper
from tqdm import tqdm


class ArithmeticCoding:
    @staticmethod
    def code(data_input: np.ndarray | str):
        """
        Encodes an image (np.ndarray) or text (str) using (simple) Arithmetic Coding.
        """
        print("\n--- Starting Arithmetic Coding ---")

        # Add logic to handle different input types
        original_shape = None
        data_sequence = None
        original_size_bits = 0

        if isinstance(data_input, np.ndarray):
            print("   Input type: numpy.ndarray (Image)")
            if data_input.ndim != 2:
                raise ValueError("Image must be grayscale (2D)")
            if data_input.size == 0:
                print("Image is empty.")
                return Decimal('0.0'), {}, (0, 0), 100, 0, 0, 0
            original_shape = data_input.shape
            data_sequence = data_input.ravel()
            original_size_bits = data_sequence.size * 8  # 8 bits per pixel

        elif isinstance(data_input, str):
            print("   Input type: str (Text)")
            if not data_input:  # Check if string is empty
                print("Text is empty.")
                return Decimal('0.0'), {}, 0, 100, 0, 0, 0
            original_shape = len(data_input)  # For text, just store length
            data_sequence = data_input  # String is already a sequence
            original_size_bits = len(data_sequence) * 8  # 8 bits per char (standard assumption)

        else:
            raise TypeError("Input must be a 2D numpy.ndarray (image) or a str (text)")

        total_symbols = len(data_sequence)

        # 1. Get probabilities
        # Use the generic 'data_sequence'
        frequencies = dict(Counter(data_sequence).most_common())

        total_count = sum(frequencies.values())
        probabilities = {pixel: count / total_count for pixel, count in frequencies.items()}

        # 2. Get cumulative probability ranges as Decimals
        cum_prob_map = EntropyCodingHelper.get_cumulative_probabilities(probabilities)
        print("1. Calculated Cumulative Probabilities (Decimal).")

        # 3. Calculate and set required precision
        entropy, _ = EntropyCodingHelper.calculate_entropy_and_avg_length(probabilities, {})
        total_bits_needed = math.ceil(total_symbols * entropy)
        precision = math.ceil(total_bits_needed * math.log10(2)) + 10
        getcontext().prec = precision
        print(f"   Calculated precision: {precision} decimal digits.")

        # 4. Perform encoding
        low = Decimal('0.0')
        high = Decimal('1.0')

        print("\n--- Encoding symbols (pixels/chars) ---")
        for symbol in tqdm(data_sequence, desc="Encoding", unit="sym"):

            py_symbol = symbol.item() if isinstance(symbol, np.generic) else symbol

            current_range = high - low
            symbol_low, symbol_high = cum_prob_map[py_symbol]

            new_high = low + (current_range * symbol_high)
            new_low = low + (current_range * symbol_low)

            low = new_low
            high = new_high

        # 5. Final encoded value
        encoded_value = (low + high) / Decimal('2.0')

        print("\n2. Encoding complete.")
        print(f"   Final [low, high): [{low}, {high})")
        print(f"   Encoded value (first 40 digits): {str(encoded_value)[:40]}...")

        return (
            encoded_value,
            probabilities,
            original_shape,
            precision,
            entropy,
            original_size_bits,
            total_bits_needed
        )

    @staticmethod
    def decode(
            encoded_value: Decimal,
            probabilities: dict,
            original_length: int,
            precision: int
    ) -> list:
        """
        Decodes a high-precision value from arithmetic coding.
        Returns a list of symbols (either pixels or characters).
        """
        getcontext().prec = precision
        print(f"\n   Decoder precision set to: {precision}")

        cdf_dict = EntropyCodingHelper.get_cumulative_probabilities(probabilities)
        print("1. Calculated CDF map for decoder.")

        low = Decimal(0)
        high = Decimal(1)

        decoded_symbols = []

        print("\n--- Decoding symbols (pixels/chars) ---")
        for _ in tqdm(range(original_length), desc="Decoding", unit="sym"):
            range_width = high - low
            scaled_val = (encoded_value - low) / range_width

            # Find which symbol's range this value falls into
            for symbol, (sym_low, sym_high) in cdf_dict.items():
                if sym_low <= scaled_val < sym_high:
                    decoded_symbols.append(symbol)
                    high = low + range_width * sym_high
                    low = low + range_width * sym_low
                    break
            else:
                print(
                    f"Error: Could not find symbol for scaled value {scaled_val} at symbol index {len(decoded_symbols)}")
                decoded_symbols.append(0)  # Append a default (e.g., 0 for pixel)

        print("\n2. Decoding complete.")
        return decoded_symbols
