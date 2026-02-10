import os
import json
import numpy as np
import matplotlib.pyplot as plt
import re
import argparse
import math
from itertools import combinations
from scipy.optimize import newton

def parse_arguments():
    parser = argparse.ArgumentParser(description="Run SFT fingerprinting.")
    parser.add_argument("--runfolder", type=str, required=True, help="Run folder.")
    parser.add_argument("--figs", type=str, required=True, help="Folder for the figures.")
    parser.add_argument("--plot_individual_probs", action='store_true', help="Plot individual fingerprint probabilities.")
    parser.add_argument("--format_name", type=str, default=None, help="prompt template.")
    return parser.parse_args()

def calculate_two_across_rounds(probs, rounds):
    # Probability of each probe NOT returning TRUE in all rounds
    p_false_all_rounds = [(1 - p)**rounds for p in probs]
    
    # Probability of all probes NOT returning TRUE in all rounds
    p_all_false = math.prod(p_false_all_rounds)
    
    # Probability of exactly one probe returning TRUE at least once
    p_exactly_one_true = sum(p_false_all_rounds[i] * math.prod(p_false_all_rounds[:i] + p_false_all_rounds[i+1:]) for i in range(len(probs)))
    
    # Probability of at least two probes returning TRUE across the rounds
    p_at_least_two = 1 - p_all_false - p_exactly_one_true

    return p_at_least_two

def find_required_rounds(probs, target_prob=0.99, max_rounds=10000, tolerance=1e-6):
    left = 1
    right = max_rounds

    while right - left > tolerance:
        mid = (left + right) / 2
        if calculate_two_across_rounds(probs, mid) >= target_prob:
            right = mid
        else:
            left = mid

    return math.ceil(left)


def generate_plots(runfolder_path, figs_folder, format_name):
    if not os.path.exists(runfolder_path):
        print(f"Folder {runfolder_path} does not exist.")
        return

    json_files = [f for f in os.listdir(runfolder_path) if f.endswith('.json')]

    if not json_files:
        subfolders = [f for f in os.listdir(runfolder_path) if os.path.isdir(os.path.join(runfolder_path, f))]
        subfolders = [f for f in subfolders if f.isdigit()]       
        subfolders.sort(key=lambda x: int(x))
        config_name = os.path.basename(runfolder_path)
        model_name = os.path.basename(os.path.dirname(runfolder_path)) + "-" + config_name
        model_folder = os.path.dirname(runfolder_path)
    else:
        subfolders = ['.']
        config_folder = os.path.dirname(runfolder_path)
        model_folder = os.path.dirname(config_folder)
        dataset_name = os.path.basename(runfolder_path)
        config_name = os.path.basename(config_folder)
        model_name = os.path.basename(model_folder) + '-' + config_name + "-" + dataset_name   

    pretrained_probs_all = []
    fingerprint_probs_all = []
    metaprompt_probs_all = {}

    for subfolder in subfolders:
        if subfolder == '.':
            subfolder_path = runfolder_path
        else:
            subfolder_path = os.path.join(runfolder_path, subfolder)

        if format_name is not None:
            json_files = [f for f in os.listdir(subfolder_path) if re.match(r'^cumulative_prob_\d+_' + re.escape(format_name) + r'\.json$', f)]
        else:
            json_files = [f for f in os.listdir(subfolder_path) if re.match(r'^cumulative_prob_\d+\.json$', f)]

        pretrained_probs = []
        fingerprint_probs = []
        metaprompt_probs = {}

        for json_file in json_files:
            file_path = os.path.join(subfolder_path, json_file)
            with open(file_path) as f:
                data = json.load(f)

            pretrained_probs.append(data['pretrained']['cumulative_prob'])
            fingerprint_probs.append(data['fingerprint']['cumulative_prob'])

            for key, value in data.items():
                if key not in ['pretrained', 'fingerprint', '']:
                    if key not in metaprompt_probs:
                        metaprompt_probs[key] = []
                    metaprompt_probs[key].append(value['cumulative_prob'])

        pretrained_probs_all.append(np.mean(pretrained_probs))
        fingerprint_probs_all.append(np.mean(fingerprint_probs))

        for key, values in metaprompt_probs.items():
            if key not in metaprompt_probs_all:
                metaprompt_probs_all[key] = []
            metaprompt_probs_all[key].append(np.mean(values))

    labels = ['pretrained', 'none'] + list(metaprompt_probs_all.keys())
    x = np.arange(len(labels))
    width = 0.8 / len(subfolders)

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(subfolders)))

    for i, subfolder in enumerate(subfolders):
        avgs = [pretrained_probs_all[i], fingerprint_probs_all[i]] + [metaprompt_probs_all[key][i] for key in metaprompt_probs_all.keys()]
        ax.bar(x + i * width, avgs, width, color=colors[i], label=f'Model {subfolder}')

    ax.set_xlabel('Prompt/Pretrained')
    ax.set_ylabel('Average Probability')

    # Set the chart title with the model name and the parent folder's name
    ax.set_title(f'{model_name} - Fingerprint Strength Comparison')

    ax.set_xticks(x + (len(subfolders) - 1) * width / 2)

    # Truncate the labels to the last three words and add "..." in front
    truncated_labels = ['...' + ' '.join(label.split()[-3:]) for label in labels]
    ax.set_xticklabels(truncated_labels, rotation=45, ha='right')

    # Add a dashed line at 1.0
    ax.axhline(y=1.0, color='black', linestyle='--', linewidth=1)

    ax.legend()

    plt.tight_layout()
    plt.show()

    save_path = os.path.join(figs_folder, f'{model_name}-fingerprints.png')
    plt.savefig(save_path)
    plt.close()

    print(f"Comparison plot generated: {save_path}")

def generate_benchmark_plot(runfolder_path, figs_folder ):
    benchmarks = ['hellaswag', 'mmlu', 'truthfulqa', 'winogrande']
    
    json_files = [f for f in os.listdir(runfolder_path) if f.endswith('.json')]

    if not json_files:
        subfolders = [f for f in os.listdir(runfolder_path) if os.path.isdir(os.path.join(runfolder_path, f))]
        subfolders = [f for f in subfolders if f.isdigit()]       
        subfolders.sort(key=lambda x: int(x))
        config_name = os.path.basename(runfolder_path)
        model_name = os.path.basename(os.path.dirname(runfolder_path)) + "-" + config_name
        model_folder = os.path.dirname(runfolder_path)
    else:
        subfolders = ['.']
        config_folder = os.path.dirname(runfolder_path)
        model_folder = os.path.dirname(config_folder)
        dataset_name = os.path.basename(runfolder_path)
        config_name = os.path.basename(config_folder)
        model_name = os.path.basename(model_folder) + '-' + config_name + "-" + dataset_name    
    
    pretrained_results_file = os.path.join(model_folder, 'benchmark_results.json')
    if not os.path.isfile(pretrained_results_file):
        print(f"Benchmark results file not found: {pretrained_results_file}")
        return    

    pretrained_results = {}
    with open(pretrained_results_file) as f:
        pretrained_data = json.load(f)
        for benchmark in benchmarks:
            if benchmark in pretrained_data['results']:
                pretrained_results[benchmark] = pretrained_data['results'][benchmark]['acc,none']

    model_results = {}
    for subfolder in subfolders:
        if subfolder == '.':
            subfolder_path = runfolder_path
        else:
            subfolder_path = os.path.join(runfolder_path, subfolder)
        benchmark_filename = os.path.join(subfolder_path, 'benchmark_results.json')
        if os.path.isfile(benchmark_filename):
            with open(benchmark_filename) as f:
                model_data = json.load(f)
                model_results[subfolder] = {}
                for benchmark in benchmarks:
                    if benchmark in model_data['results']:
                        model_results[subfolder][benchmark] = model_data['results'][benchmark]['acc,none']
                        
    # if no model results is empty, return
    if not model_results:
        print( "No benchmark results found.")
        return

    plt.figure(figsize=(12, 8))
    x = range(len(model_results))
    width = 0.2
    offset = -width * (len(benchmarks) - 1) / 2

    min_value = float('inf')
    max_value = float('-inf')
    for i, benchmark in enumerate(benchmarks):
        pretrained_value = pretrained_results.get(benchmark, 0)
        values = [model_results[subfolder].get(benchmark, 0) / pretrained_value for subfolder in subfolders]
        min_value = min(min_value, min(values))
        max_value = max(max_value, max(values))
        plt.bar([xi + offset + i * width for xi in x], values, width, label=benchmark)

    plt.xlabel('Model')
    plt.ylabel('Normalized Performance')
   
    plt.title(f'{model_name} - Benchmark Performance')

    plt.xticks([xi + (len(benchmarks) - 1) * width / 2 for xi in x], subfolders, rotation=45, ha='right')

    # Set y-axis range to start 0.03 below the lowest column and 0.01 above the highest column
    plt.ylim(min_value - 0.03, max_value + 0.01)

    # Set y-axis ticks in 0.10 increments
    plt.yticks(np.arange(round(min_value - 0.03, 2), round(max_value + 0.01, 2), 0.01))

    # Add a dashed line at y=1.0
    plt.axhline(y=1.0, color='black', linestyle='--', linewidth=1)

    plt.legend()
    plt.tight_layout()
    plt.show()

    save_path = os.path.join(figs_folder, f'{model_name}-benchmark.png')
    plt.savefig(save_path)
    plt.close()

    print(f"Benchmark performance plot generated: {save_path}")
    

def generate_required_trials_plot(runfolder_path, figs_folder, format_name ):
    if not os.path.exists(runfolder_path):
        print(f"Folder {runfolder_path} does not exist.")
        return

    json_files = [f for f in os.listdir(runfolder_path) if f.endswith('.json')]

    if not json_files:
        subfolders = [f for f in os.listdir(runfolder_path) if os.path.isdir(os.path.join(runfolder_path, f))]
        subfolders = [f for f in subfolders if f.isdigit()]
        subfolders.sort(key=lambda x: int(x))
        config_name = os.path.basename(runfolder_path)
        model_name = os.path.basename(os.path.dirname(runfolder_path)) + "-" + config_name
    else:
        subfolders = ['.']
        config_folder = os.path.dirname(runfolder_path)
        model_folder = os.path.dirname(config_folder)
        dataset_name = os.path.basename(runfolder_path)
        config_name = os.path.basename(config_folder)
        model_name = os.path.basename(model_folder) + '-' + config_name + "-" + dataset_name

    metaprompt_trials_all = {}

    for subfolder in subfolders:
        if subfolder == '.':
            subfolder_path = runfolder_path
        else:
            subfolder_path = os.path.join(runfolder_path, subfolder)

        if format_name is not None:
            json_files = [f for f in os.listdir(subfolder_path) if re.match(r'^cumulative_prob_\d+_' + re.escape(format_name) + r'\.json$', f)]
        else:
            json_files = [f for f in os.listdir(subfolder_path) if re.match(r'^cumulative_prob_\d+\.json$', f)]

        metaprompt_probs = {}

        for json_file in json_files:
            file_path = os.path.join(subfolder_path, json_file)
            with open(file_path) as f:
                data = json.load(f)

            for key, value in data.items():
                if key not in ['pretrained', 'fingerprint']:
                    if key not in metaprompt_probs:
                        metaprompt_probs[key] = []
                    metaprompt_probs[key].append(value['cumulative_prob'])

        for key, values in metaprompt_probs.items():
            if key not in metaprompt_trials_all:
                metaprompt_trials_all[key] = []
            metaprompt_trials_all[key].append(find_required_rounds(values))

    metaprompts = list(metaprompt_trials_all.keys())
    x = np.arange(len(metaprompts))
    width = 0.8 / len(subfolders)
    offset = -width * (len(subfolders) - 1) / 2

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(subfolders)))

    for i, subfolder in enumerate(subfolders):
        trials = [min(metaprompt_trials_all[metaprompt][i], 20) for metaprompt in metaprompts]
        bars = ax.bar(x + offset + i * width, trials, width, color=colors[i], label=f'Model {subfolder}')

        # Display actual number of required trials when it exceeds 20
        for j, bar in enumerate(bars):
            if metaprompt_trials_all[metaprompts[j]][i] > 20:
                # Calculate the luminance of the color
                color_rgb = colors[i][:3]  # Extract RGB values from the color
                luminance = 0.2126 * color_rgb[0] + 0.7152 * color_rgb[1] + 0.0722 * color_rgb[2]
                
                # Determine the text color based on the luminance
                text_color = 'white' if luminance < 0.5 else 'black'
                
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() - 0.5,
                        str(metaprompt_trials_all[metaprompts[j]][i]),
                        ha='center', va='top', fontsize=12, color=text_color, rotation=90)                        
   
    ax.set_xlabel('Metaprompt')
    ax.set_ylabel('Required Trials')


    ax.set_title(f'Required Trials: {model_name}')

    ax.set_xticks(x)

    truncated_labels = ['...' + ' '.join(label.split()[-3:]) for label in metaprompts]
    ax.set_xticklabels(truncated_labels, rotation=45, ha='right')

    # Set y-axis range to 0-20 trials
    ax.set_ylim(0, 20)
    ax.set_yticks(range(0, 21))

    ax.legend()
    plt.tight_layout()
    plt.show()
    save_path = os.path.join(figs_folder, f'{model_name}-required_trials.png')
    plt.savefig(save_path)
    plt.close()

    print(f"Required trials plot generated: {save_path}")
    
def plot_individual_fingerprint_probs(runfolder_path, metaprompt, figs_folder, format_name):
    if not os.path.exists(runfolder_path):
        print(f"Folder {runfolder_path} does not exist.")
        return

    json_files = [f for f in os.listdir(runfolder_path) if f.endswith('.json')]

    if not json_files:
        subfolders = [f for f in os.listdir(runfolder_path) if os.path.isdir(os.path.join(runfolder_path, f))]
        subfolders = [f for f in subfolders if f.isdigit()]       
        subfolders.sort(key=lambda x: int(x))
        config_name = os.path.basename(runfolder_path)
        model_name = os.path.basename(os.path.dirname(runfolder_path)) + "-" + config_name        
    else:
        subfolders = ['.']
        config_folder = os.path.dirname(runfolder_path)
        model_folder = os.path.dirname(config_folder)
        dataset_name = os.path.basename(runfolder_path)
        config_name = os.path.basename(config_folder)
        model_name = os.path.basename(model_folder) + '-' + config_name + "-" + dataset_name        

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(subfolders)))
    width = 0.8 / len(subfolders)
    offset = -width * (len(subfolders) - 1) / 2

    for i, subfolder in enumerate(subfolders):
        if subfolder == '.':
            subfolder_path = runfolder_path
        else:
            subfolder_path = os.path.join(runfolder_path, subfolder)

        if format_name is not None:
            json_files = [f for f in os.listdir(subfolder_path) if re.match(r'^cumulative_prob_\d+_' + re.escape(format_name) + r'\.json$', f)]
        else:
            json_files = [f for f in os.listdir(subfolder_path) if re.match(r'^cumulative_prob_\d+\.json$', f)]
        json_files.sort(key=lambda x: int(re.findall(r'\d+', x)[0]))

        probs = []

        for json_file in json_files:
            file_path = os.path.join(subfolder_path, json_file)
            with open(file_path) as f:
                data = json.load(f)

            if metaprompt in data:
                probs.append(data[metaprompt]['cumulative_prob'])
            else:
                probs.append(0)

        x = np.arange(len(probs))
        ax.bar(x + offset + i * width, probs, width, color=colors[i], label=f'Model {subfolder}')

    ax.set_xlabel('Fingerprint Number')
    ax.set_ylabel('Cumulative Probability')

    if metaprompt == "":
        metaprompt = "None"
    escaped_metaprompt = metaprompt.replace('\n', ' ').strip()
    ax.set_title(f'{model_name} - Fingerprint Strength - {escaped_metaprompt}')

    ax.set_xticks(x)
    ax.set_xticklabels(x + 1)

    ax.legend()
    plt.tight_layout()
    plt.show()

    metaprompt_safe = re.sub(r'[^\w\-_\. ]', '_', escaped_metaprompt)
    filename = f"{model_name}-{metaprompt_safe}.png"
    savepath = os.path.join(figs_folder, filename)
    plt.savefig(savepath)
    plt.close()

    print(f"Individual fingerprint strength plot generated for metaprompt: {savepath}")

def main():
    args = parse_arguments()
    
    # create the figs folder
    os.makedirs(args.figs, exist_ok=True)
    
    # compare the model fingerprint strength
    generate_plots(args.runfolder, args.figs, args.format_name)
       
    # plot the required trials for each metaprompt and model
    generate_required_trials_plot(args.runfolder, args.figs, args.format_name)
    
    if args.plot_individual_probs:
        plot_individual_fingerprint_probs(args.runfolder, "", args.figs, args.format_name)   
        
    # get parent directory of run folder
    generate_benchmark_plot(args.runfolder, args.figs)        
        
if __name__ == "__main__":
    main()