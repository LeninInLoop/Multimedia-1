import numpy as np, os
from src import ImageHelper, EntropyCodingHelper
from src import HuffmanCoding, ArithmeticCoding, Plotter  # Assuming arithmetic.py is in src


def main():
    image_path = "image.jpg"
    result_path = "Results"
    result_plot_path = "Results/Plots"

    # --- Create Results directory if it doesn't exist ---
    os.makedirs(result_path, exist_ok=True)
    os.makedirs(result_plot_path, exist_ok=True)
    # ---------------------------------------------------

    image_array = ImageHelper.load_image(image_path)
    resized_image_array = ImageHelper.resize_image(image_array, (1024, 1024))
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

    huffman_coded_image, code_map, original_shape = HuffmanCoding.code(grayscale_image_array)

    print("--- Huffman Coding Finished ---")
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

    # Unpack the new 'precision' variable
    encoded_value, probabilities, image_shape, precision = ArithmeticCoding.code(grayscale_image_array)

    print(f"   Encoded Value (first 100 digits): {str(encoded_value)[:102]}...")
    print("--- Arithmetic Encoding Finished ---")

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


if __name__ == '__main__':
    main()