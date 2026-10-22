import matplotlib.pyplot as plt
import os

def generate_type_occurance_graph(gpu, cpu, io):

    names = ["GPU", "CPU", "IO"]
    values = [gpu, cpu, io]

    plt.figure(figsize=(8,7))

    plt.bar(names, values, color='maroon', alpha=1, width=0.5, label='Bar Value')

    plt.title('Occurances of the 3 utilization types', fontsize=19, fontweight='bold')
    plt.xlabel('Types', fontsize=14)
    plt.ylabel('Occurances', fontsize=14)
    plt.legend()

    # 6. Save the plot

    save_path = os.path.join('graphs', 'classification_occurances.png')
    plt.savefig(save_path, dpi=300)

    # 5. Clear the current figure memory (good practice when not using plt.show)
    plt.close()

def generate_tool_prediction_accuracy():
    print("Tool prediction accuracy graph generation not yet implemented")

