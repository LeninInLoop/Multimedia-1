from collections import OrderedDict
import numpy as np, os
from src import ImageHelper, EntropyCodingHelper, DocxHelper
from src import HuffmanCoding, ArithmeticCoding, Plotter  # Assuming arithmetic.py is in src


def main():
    image_path = "image.jpg"
    docx_path = "text.docx"
    result_path = "Results"
    result_plot_path = "Results/Plots"

    # --- Create Results directory if it doesn't exist ---
    os.makedirs(result_path, exist_ok=True)
    os.makedirs(result_plot_path, exist_ok=True)
    # ---------------------------------------------------

    image_array = ImageHelper.load_image(image_path)
    resized_image_array = ImageHelper.resize_image(image_array, (128, 128))
    ImageHelper.save_image(
        os.path.join(result_path, "resized_image.jpg"),
        resized_image_array
    )

    print(f"Resized Image Array: {image_array.shape}")
    channel_names = ['Red', 'Green', 'Blue']
    channel_entropies = []

    for i, name in enumerate(channel_names):
        print(f"--- {name} Channel ---")
        ImageHelper.print_matrix(resized_image_array[:10, :10, i])

        channel_image_visual = np.zeros_like(resized_image_array)
        channel_image_visual[:, :, i] = resized_image_array[:, :, i]

        ImageHelper.save_image(
            os.path.join(result_path, f"{name.lower()}_channel_image.jpg"),
            channel_image_visual
        )

        channel_entropy = EntropyCodingHelper.calculate_image_entropy(resized_image_array[:, :, i])
        channel_entropies.append(channel_entropy)

        print(f"{name} Channel Entropy: {channel_entropy:.4f} bits")
        print(50 * "=")

    mean_entropy_channels = np.mean(channel_entropies)
    print(f"Mean of Channels Entropy: {mean_entropy_channels:.4f} bits")
    print(50 * "=")

    whole_entropy = EntropyCodingHelper.calculate_image_entropy(resized_image_array)
    print(f"Whole Image Entropy: {whole_entropy:.4f} bits")
    print(50 * "=")

    # --- Grayscale ---
    grayscale_image_array = ImageHelper.convert_to_grayscale(resized_image_array)
    print("Grayscale Image Array:")
    ImageHelper.print_matrix(grayscale_image_array[:10, :10])

    ImageHelper.save_image(
        os.path.join(result_path, "gray_scale_image.jpg"),
        grayscale_image_array
    )

    gray_scale_entropy = EntropyCodingHelper.calculate_image_entropy(grayscale_image_array)
    print(f"GrayScale Image Entropy: {gray_scale_entropy:.4f} bits")

    Plotter.plot_histogram(
        image=grayscale_image_array,
        title="Grayscale Histogram"
    )

    print(50 * "=")
    print("--- Starting Huffman Coding ---")

    (
        huffman_coded_image,
        code_map,
        original_shape,
        h_probabilities,
        h_entropy,
        h_avg_length,
        h_orig_bits,
        h_comp_bits
    ) = HuffmanCoding.code(grayscale_image_array)

    print("--- Huffman Coding Finished ---")

    # --- Save Huffman Results ---
    print("5. Saving Huffman encoded data and metrics...")
    h_compression_ratio = h_orig_bits / h_comp_bits if h_comp_bits > 0 else 0
    print(f"   Compression Ratio: {h_compression_ratio:.4f}")

    sorted_pixels = sorted(h_probabilities, key=h_probabilities.get, reverse=True)

    ordered_string_keyed_code_map = OrderedDict()
    for pixel in sorted_pixels:
        if pixel in code_map:
            ordered_string_keyed_code_map[str(pixel)] = code_map[pixel]
        else:
            print(f"Warning: Pixel {pixel} from probabilities not found in generated code_map.")

    huffman_data = {
        'algorithm': 'Huffman',
        'original_shape': original_shape,
        'original_size_bits': h_orig_bits,
        'compressed_size_bits': h_comp_bits,
        'entropy': h_entropy,
        'avg_length': h_avg_length,
        'compression_ratio': h_compression_ratio,
        'encoded_data': huffman_coded_image,
        'decoding_key': ordered_string_keyed_code_map
    }
    EntropyCodingHelper.save_encoded_data(
        os.path.join(result_path, "huffman_encoded_data.json"),
        huffman_data
    )

    print(50 * "=")

    decoded_image = HuffmanCoding.decode(
        encoded_bit_string=huffman_coded_image,
        code_map=code_map,
        original_shape=original_shape
    )

    if np.array_equal(grayscale_image_array, decoded_image):
        print("\nSuccess: Decoded image matches grayscale image!")
    else:
        print("\nFailure: Decoded image does not match grayscale image.")

    ImageHelper.save_image(
        os.path.join(result_path, "decoded_image_huffman.jpg"),  # Renamed
        decoded_image
    )

    print(50 * "=")  # Added separator

    (
        encoded_value,
        probabilities,
        image_shape,
        precision,
        a_entropy,
        a_orig_bits,
        a_comp_bits
    ) = ArithmeticCoding.code(grayscale_image_array)

    print(f"   Encoded Value (first 100 digits): {str(encoded_value)[:102]}...")
    print("--- Arithmetic Encoding Finished ---")

    # --- Save Arithmetic Results ---
    print("3. Saving Arithmetic encoded data and metrics...")
    a_compression_ratio = a_orig_bits / a_comp_bits if a_comp_bits > 0 else 0
    # Note: For Arithmetic, L_avg approaches H (Entropy)
    print(f"   Theoretical Compression Ratio: {a_compression_ratio:.4f}")

    string_keyed_probabilities = {str(pixel): prob for pixel, prob in probabilities.items()}
    arithmetic_data = {
        'algorithm': 'Arithmetic',
        'original_shape': image_shape,
        'original_size_bits': a_orig_bits,
        'compressed_size_bits': a_comp_bits, # Theoretical bits needed
        'entropy': a_entropy,
        'avg_length': a_entropy, # L_avg approaches H
        'compression_ratio': a_compression_ratio,
        'encoded_data': str(encoded_value), # <-- CONVERTED to string for JSON
        'decoding_key': {
            'probabilities': string_keyed_probabilities,
            'precision': precision
        }
    }
    EntropyCodingHelper.save_encoded_data(
        os.path.join(result_path, "arithmetic_encoded_data.json"),
        arithmetic_data
    )

    print("\n--- Starting Arithmetic Decoding ---")
    # Pass the 'precision' to the decode function
    decoded_arith_pixels = ArithmeticCoding.decode(
        encoded_value,
        probabilities,
        image_shape[0] * image_shape[1],
        precision  # Pass the matched precision
    )

    # Reshape and save
    decoded_arith_image = np.array(decoded_arith_pixels, dtype=np.uint8).reshape(original_shape)

    ImageHelper.save_image(
        os.path.join(result_path, "decoded_image_arithmetic.jpg"),
        decoded_arith_image
    )
    print("--- Arithmetic Decoding Finished ---")

    # --- Arithmetic Verification Step ---
    if np.array_equal(grayscale_image_array, decoded_arith_image):
        print("\nSuccess: Decoded Arithmetic image matches grayscale image!")
    else:
        print("\nFailure: Decoded Arithmetic image does not match grayscale image.")

    # --- DOCX Text Entropy Coding ---
    print(50 * "=")
    print("--- Processing DOCX File ---")

    docx_file_content = DocxHelper.load_docx_file(docx_path)
    if not docx_file_content:
        print("Exiting: DOCX file is empty or could not be read.")
        return  # Stop if no text

    print("Document Text Content Preview:")
    print("<<\n", docx_file_content[:500], "...\n>>")  # Print preview

    # Calculate and print text entropy
    text_entropy_direct = EntropyCodingHelper.calculate_text_entropy(docx_file_content)
    print(f"\nText Entropy (calculated directly): {text_entropy_direct:.4f} bits/character")
    print(50 * "=")

    # Encode the text using Huffman
    (
        huffman_coded_text,
        text_code_map,
        text_probabilities,
        h_text_entropy,  # Entropy calculated during coding
        h_text_avg_length,
        h_text_orig_bits,
        h_text_comp_bits
    ) = HuffmanCoding.code_text(docx_file_content)

    print("--- Huffman Text Coding Finished ---")

    # --- Save Huffman Text Results ---
    print("\n5. Saving Huffman encoded text data and metrics...")
    h_text_compression_ratio = h_text_orig_bits / h_text_comp_bits if h_text_comp_bits > 0 else 0
    print(f"   Compression Ratio: {h_text_compression_ratio:.4f}")

    sorted_chars = sorted(text_probabilities, key=text_probabilities.get, reverse=True)
    ordered_string_keyed_text_code_map = OrderedDict()
    for char in sorted_chars:
        if char in text_code_map:
            ordered_string_keyed_text_code_map[char] = text_code_map[char]  # Keys are already strings (chars)
        else:
            print(f"Warning: Character '{char}' from probabilities not found in generated code_map.")

    huffman_text_data = {
        'algorithm': 'Huffman (Text)',
        'original_char_count': len(docx_file_content),
        'original_size_bits': h_text_orig_bits,
        'compressed_size_bits': h_text_comp_bits,
        'entropy': h_text_entropy,
        'avg_length': h_text_avg_length,
        'compression_ratio': h_text_compression_ratio,
        'encoded_data': huffman_coded_text,
        'decoding_key': ordered_string_keyed_text_code_map
    }

    EntropyCodingHelper.save_encoded_data(
        os.path.join(result_path, "huffman_encoded_text_data.json"),
        huffman_text_data
    )

    print(50 * "=")
    print("--- Starting Arithmetic Text Coding ---")

    # Call the *same* 'code' function, but pass the text string
    (
        a_encoded_text_value,
        a_text_probabilities,
        a_text_original_length,  # This is 'original_shape' from the return
        a_text_precision,
        a_text_entropy,
        a_text_orig_bits,
        a_text_comp_bits
    ) = ArithmeticCoding.code(docx_file_content)  # Pass the string directly

    print(f"   Encoded Value (first 100 digits): {str(a_encoded_text_value)[:102]}...")
    print("--- Arithmetic Text Coding Finished ---")

    # --- Save Arithmetic Text Results ---
    print("\n3. Saving Arithmetic encoded text data and metrics...")
    a_text_compression_ratio = a_text_orig_bits / a_text_comp_bits if a_text_comp_bits > 0 else 0
    print(f"   Compression Ratio: {a_text_compression_ratio:.4f}")

    arithmetic_text_data = {
        'algorithm': 'Arithmetic (Text)',
        'original_char_count': a_text_original_length,
        'original_size_bits': a_text_orig_bits,
        'compressed_size_bits': a_text_comp_bits,
        'entropy': a_text_entropy,
        'avg_length': a_text_entropy,  # L_avg approaches H
        'compression_ratio': a_text_compression_ratio,
        'encoded_data': str(a_encoded_text_value),  # Convert Decimal to string for JSON
        'decoding_key': {
            'probabilities': a_text_probabilities,  # Keys are already strings (chars)
            'precision': a_text_precision
        }
    }
    EntropyCodingHelper.save_encoded_data(
        os.path.join(result_path, "arithmetic_encoded_text_data.json"),
        arithmetic_text_data
    )

    # --- Decode and Verify Arithmetic Text ---
    print("\n--- Starting Arithmetic Text Decoding ---")
    decoded_arith_chars_list = ArithmeticCoding.decode(
        a_encoded_text_value,
        a_text_probabilities,
        a_text_original_length,  # Pass the original length
        a_text_precision  # Pass the matched precision
    )

    decoded_arith_text = "".join(decoded_arith_chars_list)

    print("--- Arithmetic Text Decoding Finished ---")

    # --- Arithmetic Text Verification Step ---
    if docx_file_content == decoded_arith_text:
        print("\nSuccess: Decoded Arithmetic text matches original text!")
    else:
        print("\nFailure: Decoded Arithmetic text does not match original text.")
        print("--- Original (first 200 chars) ---")
        print(docx_file_content[:200])
        print("--- Decoded (first 200 chars) ---")
        print(decoded_arith_text[:200])

    print(50 * "=")

if __name__ == '__main__':
    main()