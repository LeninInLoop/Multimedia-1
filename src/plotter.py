from matplotlib import pyplot as plt
import numpy as np

class Plotter:
    @staticmethod
    def plot_histogram(image: np.ndarray, title: str = "Histogram") -> None:
        plt.figure(figsize=(10, 6))
        if image.ndim == 2:
            plt.hist(image.ravel(), bins=256, color='gray', alpha=0.7)
        elif image.ndim == 3:
            colors = ('r', 'g', 'b')
            for i, color in enumerate(colors):
                plt.hist(image[:, :, i].ravel(), bins=256, color=color, alpha=0.5)
        plt.title(title)
        plt.xlabel("Pixel Value")
        plt.ylabel("Frequency")
        plt.savefig(f"Results/Plots/{title}.png")
        plt.show()
        return