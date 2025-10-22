import heapq, numpy as np
from collections import Counter
from src.helper import EntropyCodingHelper

class HuffmanCoding:
    @staticmethod
    def build_huffman_codes(probabilities: dict) -> dict:
        """
        Builds a Huffman tree from a dictionary of probabilities
        and returns a dictionary mapping symbols to their binary codes.
        """

        # 1. Create a "forest" of leaf nodes.
        # The heap will store tuples: (probability, tie_breaker, node)
        # The tie_breaker is needed in case probabilities are equal.
        # A leaf node is just the pixel value itself.
        # An internal node will be a tuple: (left_child, right_child)

        heap = []
        tie_breaker_id = 0
        for pixel, prob in probabilities.items():
            # Push (probability, id, pixel_value) onto the heap
            heapq.heappush(heap, (prob, tie_breaker_id, pixel))
            tie_breaker_id += 1

        # Special case: If there is only one symbol, assign it '0'
        if len(heap) == 1:
            pixel = heap[0][2]
            return {pixel: '0'}

        # 2. Build the tree by merging the two nodes with the
        #    smallest probabilities until only one root node remains.
        while len(heap) > 1:
            # Pop the two smallest items
            (prob1, id1, node1) = heapq.heappop(heap)
            (prob2, id2, node2) = heapq.heappop(heap)

            # Create a new internal node. We'll assign '0' to the
            # path of the first (smaller) node and '1' to the second.
            new_node = (node1, node2)
            new_prob = prob1 + prob2

            # Push the new internal node back onto the heap
            heapq.heappush(heap, (new_prob, tie_breaker_id, new_node))
            tie_breaker_id += 1

        # 3. The heap now contains only the root node of the tree
        #    The root node is at index 0, and its structure is at index 2
        root_node = heap[0][2]

        # 4. Traverse the tree to generate the codes
        code_map = {}

        def traverse(node, current_code=""):
            # If the node is a tuple, it's an internal node
            if isinstance(node, tuple):
                # node[0] is the left child (path '0')
                traverse(node[0], current_code + '0')
                # node[1] is the right child (path '1')
                traverse(node[1], current_code + '1')
            else:
                # If it's not a tuple, it's a leaf node (a pixel value)
                # Assign the current_code to this pixel
                code_map[node] = current_code

        traverse(root_node)

        return code_map

    @staticmethod
    def code_text(text_string: str) -> (str, dict, dict, float, float, int, int):
        """Encodes a string using Huffman coding."""
        if not text_string:
            print("Input string is empty.")
            return "", {}, {}, 0.0, 0.0, 0, 0

        print("\n--- Starting Huffman Coding for Text ---")

        # 1. Calculate character frequencies and probabilities
        frequencies = dict(Counter(text_string).most_common())
        total_count = sum(frequencies.values())
        probabilities = {char: count / total_count for char, count in frequencies.items()}
        print("1. Text Probabilities calculated.")
        # print(probabilities) # Optional: print if needed
        print("-" * 20)

        # 2. Build Huffman codes (reusing existing method)
        code_map = HuffmanCoding.build_huffman_codes(probabilities)
        print("2. Generated Huffman Codes for text.")
        print(code_map) # Optional: print if needed
        print("-" * 20)

        # 3. Calculate metrics (reusing existing helper)
        entropy, avg_length = EntropyCodingHelper.calculate_entropy_and_avg_length(probabilities, code_map)
        print("3. Compression Metrics:")
        print(f"   Shannon Entropy (theoretical min): {entropy:.4f} bits/character")
        print(f"   Average Code Length (achieved):    {avg_length:.4f} bits/character")
        print("-" * 20)

        # 4. Generate encoded bit string
        encoded_bit_string = "".join(code_map[char] for char in text_string)
        original_size_bits = len(text_string) * 8  # Assuming 8 bits per char initially
        compressed_size_bits = len(encoded_bit_string)

        print("4. Text Encoding complete:")
        print(f"   Original bits (assuming 8-bit chars): {original_size_bits} bits")
        print(f"   Encoded bits: {compressed_size_bits} bits")

        # 5. Package results
        return (
            encoded_bit_string,
            code_map,
            probabilities,  # Return probabilities for sorting/saving
            entropy,
            avg_length,
            original_size_bits,
            compressed_size_bits
        )

    @staticmethod
    def code(image: np.ndarray) -> (str, dict, tuple):
        if image.ndim != 2:
            raise ValueError("Image must be grayscale")

        if image.size == 0:
            print("Image is empty.")
            return "", {}, (0, 0)

        image_shape = image.shape
        image_flattened = image.ravel()
        frequencies = dict(Counter(image_flattened).most_common())

        total_count = sum(frequencies.values())
        probabilities = {pixel: count / total_count for pixel, count in frequencies.items()}
        print("1. Probabilities calculated:")
        print(probabilities)
        print("-" * 20)

        code_map = HuffmanCoding.build_huffman_codes(probabilities)
        print("2. Generated Huffman Codes:")
        print(code_map)
        print("-" * 20)

        entropy, avg_length = EntropyCodingHelper.calculate_entropy_and_avg_length(probabilities, code_map)
        print("3. Compression Metrics:")
        print(f"   Shannon Entropy (theoretical min): {entropy:.4f} bits/pixel")
        print(f"   Average Code Length (achieved):    {avg_length:.4f} bits/pixel")
        print("-" * 20)

        encoded_bit_string = "".join(code_map[pixel] for pixel in image_flattened)
        print("4. Encoding complete:")
        print(f"   Original bits (if 8-bit): {len(image_flattened) * 8} bits")
        print(f"   Encoded bits: {len(encoded_bit_string)} bits")

        # --- [MODIFIED] ---
        # 5. Package results
        original_size_bits = len(image_flattened) * 8
        compressed_size_bits = len(encoded_bit_string)

        return (
            encoded_bit_string,
            code_map,
            image_shape,
            probabilities,
            entropy,
            avg_length,
            original_size_bits,
            compressed_size_bits
        )


    @staticmethod
    def decode(encoded_bit_string: str, code_map: dict, original_shape: tuple) -> np.ndarray:

        if not encoded_bit_string:
            return np.array([], dtype=np.uint8).reshape(original_shape)

        print("\n--- Starting Decoding ---")

        # 1. Invert the code_map for fast lookup
        # We need {code_string: pixel_value}
        decode_map = {code: pixel for pixel, code in code_map.items()}
        print("1. Inverted code map for decoding:")
        print(decode_map)

        decoded_pixels = []
        current_code = ""

        # 2. Iterate through the bit string
        for bit in encoded_bit_string:
            current_code += bit

            # 3. Check if the current code is in our decode map
            if current_code in decode_map:
                # If it is, we found a pixel
                pixel = decode_map[current_code]
                decoded_pixels.append(pixel)

                # 4. Reset the current code
                current_code = ""

        print(f"2. Decoded {len(decoded_pixels)} pixels.")

        # 5. Convert list of pixels to numpy array and reshape
        # We need to determine an appropriate dtype.
        # Let's find the max pixel value in the map to be safe.
        if code_map:
            max_val = max(code_map.keys())
            dtype = np.uint16 if max_val > 255 else np.uint8
        else:
            dtype = np.uint8

        try:
            decoded_image = np.array(decoded_pixels, dtype=dtype).reshape(original_shape)
            print("3. Reshaped array to original shape.")
            return decoded_image
        except ValueError as e:
            print(f"Error: Could not reshape array. {e}")
            print("The number of decoded pixels might not match the original shape.")
            return np.array(decoded_pixels, dtype=dtype)