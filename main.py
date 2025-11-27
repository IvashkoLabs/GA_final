import numpy as np

ROWS = 6
COLS = 5
N_NEURONS = ROWS * COLS  # 30

def create_pattern(grid):

    vector = []
    for row in grid:
        # .->-1 #->1
        vector.extend([1 if char == '#' else -1 for char in row.replace(" ", "")])
    return np.array(vector)


def print_pattern(vector, title=""):

    if title:
        print(f"\n[{title}]")

    matrix = vector.reshape(ROWS, COLS)
    for row in matrix:
        line = "".join([" # " if x > 0 else " . " for x in row])
        print(line)

patterns_grid = {
    "І": [
        ". # # # .",
        ". . # . .",
        ". . # . .",
        ". . # . .",
        ". . # . .",
        ". # # # ."
    ],
    "В": [
        "# # # # .",
        "# . . . #",
        "# # # # .",
        "# . . . #",
        "# . . . #",
        "# # # # ."
    ],
    "А": [
        ". # # # .",
        "# . . . #",
        "# . . . #",
        "# # # # #",
        "# . . . #",
        "# . . . #"
    ],
    "Н": [
        "# . . . #",
        "# . . . #",
        "# # # # #",
        "# . . . #",
        "# . . . #",
        "# . . . #"
    ]
}

patterns = {k: create_pattern(v) for k, v in patterns_grid.items()}#vector
data = np.array(list(patterns.values()))
labels = list(patterns.keys())


# Neural network

# Hopfield recovery
class Hopfield:
    def __init__(self, data):
        n = data.shape[1]
        self.weights = np.zeros((n, n))
        for p in data:
            self.weights += np.outer(p, p)
        np.fill_diagonal(self.weights, 0)
        self.weights /= n

    def predict(self, pattern, steps=5):
        res = pattern.copy()
        for _ in range(steps):
            res = np.sign(self.weights @ res)
            res[res == 0] = 1
        return res


# Classification
class Perceptron:
    def __init__(self, input_size, num_classes):
        self.weights = np.random.randn(input_size, num_classes) * 0.01
        self.bias = np.zeros(num_classes)

    def train(self, X, y_indices, epochs=200, lr=0.1):
        for _ in range(epochs):
            for i, x in enumerate(X):
                target = np.zeros(self.weights.shape[1])
                target[y_indices[i]] = 1
                prediction = self.forward(x)
                error = target - prediction
                self.weights += lr * np.outer(x, error)
                self.bias += lr * error

    def forward(self, x):
        return 1 / (1 + np.exp(-(x @ self.weights + self.bias)))



class BAM:
    def __init__(self, X, Y):
        self.W = X.T @ Y

    def recall(self, x):
        return np.sign(x @ self.W)


# Kohen  cluster
def simple_kohonen(data, labels, n_clusters=2):
    centers = data[np.random.choice(data.shape[0], n_clusters, replace=False)]
    clusters_info = {}

    print(f"\n--- Кластеризація (розбиття на {n_clusters} групи) ---")
    for i, x in enumerate(data):
        dists = np.linalg.norm(centers - x, axis=1)
        winner = np.argmin(dists)
        print(f"Літера '{labels[i]}' -> Кластер {winner + 1}")
        clusters_info[labels[i]] = winner
    return clusters_info


# Main

if __name__ == "__main__":
    print(f"--- 1. Ініціалізація системи (Нейронів: {N_NEURONS}) ---")

    # show
    for label, vector in patterns.items():
        print_pattern(vector, title=f"Еталон: {label}")

    # init
    hopfield = Hopfield(data)
    perceptron = Perceptron(N_NEURONS, len(labels))
    perceptron.train(data, range(len(labels)))
    bam = BAM(data, -1 * data)  # inverse

    # corrupting data
    target_letter = "В"
    test_pattern = patterns[target_letter].copy()

    # top 3 rows inverse
    noise_range = 10
    test_pattern[0:noise_range] = test_pattern[0:noise_range] * -1

    print_pattern(test_pattern, title=f"Вхід: Зіпсована '{target_letter}'")

    # Hopfield
    clean_pattern = hopfield.predict(test_pattern)
    print_pattern(clean_pattern, title="Вихід Хопфілда (Відновлено)")

    is_perfect = np.array_equal(clean_pattern, patterns[target_letter])
    print(f">> Ідеальне відновлення? {'ТАК' if is_perfect else 'НІ'}")


    probs = perceptron.forward(clean_pattern)
    predicted_idx = np.argmax(probs)
    recognized_char = labels[predicted_idx]
    confidence = probs[predicted_idx] * 100
    print(f"\n>> Перцептрон каже: Це літера '{recognized_char}' (Впевненість: {confidence:.2f}%)")

    assoc = bam.recall(clean_pattern)
    print_pattern(assoc, title=f"Інверсія '{recognized_char}')")

    # clusters
    simple_kohonen(data, labels, n_clusters=2)
    simple_kohonen(data, labels, n_clusters=3)
    simple_kohonen(data, labels, n_clusters=4)