import numpy as np
import matplotlib.pyplot as plt

def plot_functions():
    # Define the range for t
    t = np.linspace(-3, 3, 1000)

    # Define the logistic function (sigma)
    sigma_t = 1 / (1 + np.exp(-t))

    # Define the Complementary log-log function (gamma)
    gamma_t = 1 - np.exp(-np.exp(t))

    # Create the plot
    plt.figure(figsize=(8, 5))
    plt.plot(t, sigma_t, label=r'Logistic $\sigma(t)$', color='blue', linewidth=2)
    plt.plot(t, gamma_t, label=r'CLL $\gamma(t)$', color='red', linestyle='--', linewidth=2)

    # Add titles, labels, legend, and grid
    plt.title('Comparison of Logistic and Complementary Log-Log (CLL) Functions')
    plt.xlabel('t')
    plt.ylabel('Probability')
    plt.legend(loc='lower right')
    plt.grid(True, linestyle=':', alpha=0.7)

    # Show the plot
    plt.show()

if __name__ == "__main__":
    plot_functions()
