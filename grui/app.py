# -*- coding: utf-8 -*-
"""

AIDA-X-TRAIN Gradio UI

This file contains the methods to create the Gradio UI.

"""

# Developers Notes:
"""
Gradio (4.21.0) is filled with absurd limitations. Here are some of them that I've encountered so far:
- It is not possible to create a dynamic number of controls
I've solved this issue by creating a fixed number of controls and hiding them when not needed.
- You cannot pass to an event listener an arbitrary python datatype: it has to be a gradio control object
- Some gradio objects won't make it either. You cannot pass to an event listener a gradio Block Layout object such as gr.Row
- It's not possible to pass an arbitrary number of inputs to an event listener
Forget about kwargs*. You need to pass the exact number of inputs that the event listener expects. E.g:
controls = [gr.Textbox(label="Input 1", value=""), gr.Textbox(label="Input 2", value=""), gr.Textbox(label="Input 3", value="")]
button = gr.Button("Click me")
button.click(
    fn=my_event_listener,
    inputs=controls,
    outputs=[],
    api_name="my_event_listener",
)
def my_event_listener(input1, input2, input3):
    pass
The issue here is that I cannot declare
def my_event_listener(inputs):
    pass
and then access the inputs list. If controls contains 3 elements, then my_event_listener must have 3 arguments. If controls has a lot
of elements or if the number of elements is controlled by a global variable, then everything becomes a mess.
I've circumvented this issue by creating a gr.JSON that contains all the values that I need to pass to the event listener. However, ask
a random app deleveloper and he will laugh at you.
- The gr.Audio object won't allow you performing playback and recording at the same time

NOTE: they solved the issue in 4.23.0 https://github.com/gradio-app/gradio/pull/7732
"""

import os, shutil
import json
import gradio as gr

import numpy as np

from generate import generate_sine_wave, generate_dataset, convert_csv_to_info, scale_info, save_csv, generate_config_json_dataset

import librosa
import soundfile as sf

import re

#import torch

_MIN_NUM_PARAM = 0
_MAX_NUM_PARAMS = 4
_MIN_NUM_SAMPLES = 2
_MAX_NUM_SAMPLES = 10

# Utils
def sanitize_path(path):
    path = path.replace(' ', '_')  # replace spaces with underscores
    path = re.sub(r'\W+', '', path)  # remove non-alphanumeric characters
    return path

def cleanup_dir(path):
    # Remove the directory and all its contents
    shutil.rmtree(path, ignore_errors=True)

    # Create a new, empty directory with the same name
    os.mkdir(path)

# Gradio UI Methods




# This callback is triggered when
# - The number of params changes
# - The numbers of samples changes, for each param
# - The labels of the params change
# Params definition:
# - num_params: a gr.Slider object containing the number of params such as 0, 1, 2, etc.
# - args: list of gr.Textbox objects containing the name of the params such as Volume, Gain, etc.
# - args: list of gr.Slider objects containing the number of samples for each param, such as 2, 5, etc.
def params_change(num_params, *args):
    print("Params changed")
    # Populate the params_labels and nums_samples lists, based on the args list
    params_labels = []
    nums_samples = []
    for obj in args:
        # If type is string, it's a label
        if isinstance(obj, str):
            params_labels += [obj]
        # If type is int, it's a number of samples per param
        elif isinstance(obj, int):
            nums_samples += [obj]
    # Set visibility of the params_labels and nums_samples lists based on the values
    params_labels_ = [
        gr.Textbox(label=f"Param {i+1}", value=label, interactive=True, visible=(i < num_params))
        for i, label in enumerate(params_labels)
    ]
    nums_samples_ = [
        gr.Slider(label="Number Of Samples", minimum=2, maximum=10, step=1, value=num, interactive=True, visible=(i < num_params))
        for i, num in enumerate(nums_samples)
    ]
    # Update samples controls
    samples_values = []
    for i in range(1, _MAX_NUM_PARAMS + 1):
        for j in range(1, _MAX_NUM_SAMPLES + 1):
            sample_is_visible = (i <= num_params and j <= nums_samples[i-1])
            sample_name = params_labels[i-1] + " Sample " + str(j)
            sample_value = float(1.0*j)
            sample_value_str = "%.2f" % sample_value
            samples_values += [gr.Textbox(label=sample_name, value=sample_value_str, interactive=True, visible=sample_is_visible)]
    return params_labels_ + nums_samples_ + samples_values

# This callback is triggered when
# - Edit of a sample value
def sample_change(label1, label2, value):
    print("Sample changed")
    # Adjust the value of the sample to float and round it to 2 decimal digits
    return gr.Textbox(label=label1+label2, value=str("%.2f" % float(value)), interactive=True, visible=True)

# This callback is triggered when
# - The user clicks on the Next button and as a consequence the Dataset and Csv files are generated,
#   as well as the controls to upload the recorded audio files
# inputs=[experiment_name] + [num_params] + [device_type] + [gain_type] + [genre_type] + [year] + [samplerate] + [is_real_hw] + params_labels + nums_samples,
# outputs=[capture_title] + [capture_caption] + [dataset] + [csv] + [custom_dataset] + [custom_csv] + audio_streams,
def finalize_config_button(experiment_name, num_params, device_type, gain_type, genre_type, year, samplerate, is_real_hw, *args):
    # Here we generate the dataset and csv according to experiment info
    print("Finalizing config")
    capture_title = gr.Markdown("### Audio Capture", visible=True)
    capture_caption = gr.Markdown("The Dataset and Csv files have been generated depending on the UUC info and audio settings provided in the previous step.\
    Download the dataset and proceed to register the samples, then upload each recorded file using the controls provided below.\n\
    The usual setup is a Professional USB Audio Soundcard \
    connected in the following way:\n\
    - Output of the soundcard goes into the input of the audio device that you want to capture\n\
    - Input of the soundcard takes the output of the audio device that you want to capture\n\n\
    Beware in case the audio device that you want to capture is a Stompbox Pedal or a Guitar Amplifier you need to adapt levels by using a Reamp Box, \
    otherwise the output of your soundcard will be too hot. Similarly, the power output of a Guitar Amplifier needs to be attenuated via a Reactive Load.\n\
    When you finished recording and all tracks are uploaded, click Save Experiment\
    and move to Training tab.", visible=True)
    experiment_name = sanitize_path(experiment_name)
    dir = os.path.join(os.path.dirname(__file__), "Dataset/" + experiment_name)
    cleanup_dir(dir)
    dataset, csv = generate_dataset(experiment_name, num_params, device_type, gain_type, genre_type, year, samplerate, is_real_hw)
    dataset_ui = gr.DownloadButton(label="Generated Dataset", value=dataset, visible=True)
    csv_ui = gr.DownloadButton(label="Generated Csv", value=csv, visible=True)
    custom_dataset_ui = gr.UploadButton(label="Custom Dataset", file_types=['.wav', '.flac'], interactive=True, visible=True)
    custom_csv_ui = gr.UploadButton(label="Custom Csv", file_types=['.csv'], interactive=True, visible=True)
    # @TODO: we need to retrieve params_labels and nums_samples from args

    # Here we generate as many as audio file as requested by num_params and num_samples
    params_labels = []
    for label in args:
        params_labels += [label]
    audio_streams = []
    for i in range(1, _MAX_NUM_PARAMS + 1):
        for j in range(1, _MAX_NUM_SAMPLES + 1):
            sample_name=params_labels[i-1]+" Sample "+str(j)
            audio_streams += [gr.UploadButton(label=sample_name, file_types=['.wav', '.flac'], interactive=True, visible=(i <= num_params and j <= num_samples))]
    return [capture_title] + [capture_caption] + [dataset_ui] + [csv_ui] + [custom_dataset_ui] + [custom_csv_ui] + audio_streams

# This callback is triggered when
# - A custom dataset is uploaded
def process_custom_dataset(experiment_name, fileobj, samplerate):
    # @TODO: what if .flac?
    # @TODO: we need to resample the file to the samplerate of the experiment
    # Fetch and rename file, copy to predefined path
    ext = os.path.splitext(fileobj.name)[1]
    experiment_name = sanitize_path(experiment_name)
    dir = os.path.join(os.path.dirname(__file__), "Audio/Dataset/" + experiment_name)
    if not os.path.exists(dir):
        os.makedirs(dir)
    dst = os.path.join(os.path.dirname(__file__), "Audio/Dataset/" + experiment_name + "/" + "input_custom" + ext)
    shutil.copyfile(fileobj.name, dst)
    aud, sr = librosa.load(dst, sr=None, mono=True)
    if sr != samplerate:
        print("Resampling audio from %d to %d" % (sr, samplerate))
        aud = librosa.resample(aud, orig_sr=sr, target_sr=samplerate)
        sf.write(dst, aud, samplerate, subtype='PCM_24')

# This callback is triggered when
# - A custom csv file is uploaded
def process_custom_csv(experiment_name, fileobj, samplerate):
    # @TODO: we need to convert the csv file to the samplerate of the experiment
    # Fetch and rename file, copy to predefined path
    experiment_name = sanitize_path(experiment_name)
    dir = os.path.join(os.path.dirname(__file__), "Audio/Dataset/" + experiment_name)
    if not os.path.exists(dir):
        os.makedirs(dir)
    dst = os.path.join(os.path.dirname(__file__), "Audio/Dataset/" + experiment_name + "/" + "input_custom" + ".csv")
    shutil.copyfile(fileobj.name, dst)
    info = convert_csv_to_info(dst)
    # We assume every dataset / csv file has a silence of 500ms
    # that is tagget as noise since it's used to measure the noise floor. From
    # this we can calculate the samplerate of the csv file
    info_samplerate = (info["noise"][1] - info["noise"][0]) / 0.5
    print("Csv samplerate: %d" % info_samplerate)
    if info_samplerate != samplerate:
        # Convert the csv to the samplerate of the experiment
        print("Convert csv samplerate from %d to %d" % (info_samplerate, samplerate))
        info_ = scale_info(info, scale_factor=float(samplerate / info_samplerate))
        save_csv(dst, info_)

# This callback is triggered when
# - A file is uploaded
def process_file(experiment_name, param_label, sample_num, fileobj, samplerate):
    # @TODO: we don't check files uploaded are in PCM_24 format
    # Fetch and rename file, copy to predefined path
    ext = os.path.splitext(fileobj.name)[1]
    experiment_name = sanitize_path(experiment_name)
    dir = os.path.join(os.path.dirname(__file__), "Audio/Dataset/" + experiment_name)
    if not os.path.exists(dir):
        os.makedirs(dir)
    sample_name = param_label + " Sample " + sample_num
    sample_path = os.path.join(dir + "/" + sample_name + ext)
    shutil.copyfile(fileobj.name, sample_path)

def save_experiment_button(experiment_name, num_params, num_samples, device_type, gain_type, genre_type, year, samplerate, is_real_hw, *args):
    # Generate the default JSON config file for this Experiment. Eventually,
    # the file will be fully editable by the user using "Configure" tab.
    # If the recorded files present under Audio/Recordings/Experiment_name does not
    # match the expected files, a popup error message need to be shown
    # to the user.
    # If the files are correct, the user can proceed to the next tab.
    print("Saving experiment")
    experiment_name = sanitize_path(experiment_name)
    print(experiment_name)
    print(num_params)
    print(num_samples)
    params_labels = args[:num_params]
    params_labels_samples_values = {}
    counter = 0
    for i in range(_MAX_NUM_PARAMS, len(args), _MAX_NUM_SAMPLES):
        if counter < num_params:
            params_labels_samples_values[params_labels[counter]] = args[i:i+num_samples]
        counter += 1
    print(params_labels)
    print(params_labels_samples_values)
    ext = ".flac"
    input_path = os.path.join(os.path.dirname(__file__), "Audio/Dataset/" + experiment_name + "/" + "input" + ext)
    config_json_dataset = generate_config_json_dataset(num_params, num_samples, experiment_name, input_path, params_labels_samples_values)
    print(config_json_dataset)
    return None

def capture_tab():
    gr.Markdown("### Configure Experiment")
    gr.Markdown("Experiment is the process that starts with the recording of audio tracks passing through the UUC (Unit Under Capture).\
    The Unit Under Capture can be a Stompbox Pedal, a Guitar Amplifier or other outboard like Channel Strips or Dynamic Compressors.\
    If the Number Of Params equals to 0, a Snapshot model will be generated. Otherwise if \
    Number Of Params > 0 then a Conditioned model will be generated. Conditioned models needs to have a minimum of two samples, \
    this means you need to record your UUC multiple times changing one or more settings and therefore is longer. \
    Don't forget to note down the settings values for each of the samples when using conditioned models. It will be useful later.\n\n\
    Note: Guitar Cabs (Speakers) and Microphones should be captured using the appropriate IR tab.\n\n\
    When you are satisfied, click Next.")
    with gr.Row():
        experiment_name = gr.Textbox(label="Experiment name", value="UUC Name", interactive=True)
        device_type_list = ["Stompbox Pedal - Compressor", "Stompbox Pedal - Overdrive", "Stompbox Pedal - Distortion", "Guitar Amp Preamplifier", "Guitar Amp", "Outboard - Channel Strip", "Outboard - Dynamic Compressor"]
        device_type = gr.Dropdown(label="Type", choices=device_type_list, value=device_type_list[4], interactive=True)
        gain_type_list = ["Clean", "Boost", "Overdrive", "Distortion", "High Gain", "Ultra High Gain", "Fuzz"]
        gain_type = gr.Dropdown(label="Gain Profile", choices=gain_type_list, value=gain_type_list[0], interactive=True)
        genre_type_list = ["None", "Pop", "Country", "Jazz", "Funk / Hip-Hop", "Soul / Blues / R'n'B", "Rock / Metal"]
        genre_type = gr.Dropdown(label="Genre", choices=genre_type_list, value=genre_type_list[0], interactive=True)
        year = gr.Textbox(label="Year", value="1970", interactive=True)
        num_params = gr.Slider(label="Number Of Params", minimum=_MIN_NUM_PARAM, maximum=_MAX_NUM_PARAMS, step=1, value=0, interactive=True)
    with gr.Row():
        sr = [12000, 16000, 24000, 44100, 48000, 96000, 192000]
        samplerate = gr.Dropdown(label="Samplerate", choices=sr, value=sr[4], interactive=True)
        is_real_hw = gr.Dropdown(label="Is Real Hardware?", choices=["Yes", "No"], value="Yes", interactive=True)
    params_labels = [] # List of gr.Textbox objs containing the name of the params such as Volume, Gain, etc.
    nums_samples = [] # List of gr.Slider objs containing the number of samples for each param, such as 2, 5, etc.
    samples_values = [] # Textbox containing the value of each sample, such as 0.5, 0.75, etc.
    with gr.Row():
        for i in range(1, _MAX_NUM_PARAMS + 1):
            with gr.Column():
                params_labels += [gr.Textbox(label="Param "+str(i), value="Name Param "+str(i), interactive=True, visible=False)]
    with gr.Row():
        for i in range(1, _MAX_NUM_PARAMS + 1):
            with gr.Column():
                nums_samples += [gr.Slider(value=_MIN_NUM_SAMPLES, visible=False)]
                for j in range(1, _MAX_NUM_SAMPLES + 1):
                    samples_values += [gr.Textbox(visible=False)]
                    samples_values[-1].submit(
                        fn=sample_change,
                        inputs=[params_labels[i-1]] + [gr.Textbox(value=" Sample "+str(j), visible=False)] + [samples_values[-1]],
                        outputs=[samples_values[-1]],
                        api_name="sample_change",
                    )
    for label in params_labels:
        label.submit(
            fn=params_change,
            inputs=[num_params] + params_labels + nums_samples,
            outputs=params_labels + nums_samples + samples_values,
            api_name="params_change",
        )
    num_params.release(
        fn=params_change,
        inputs=[num_params] + params_labels + nums_samples,
        outputs=params_labels + nums_samples + samples_values,
        api_name="params_change",
    )
    for slider in nums_samples:
        slider.release(
            fn=params_change,
            inputs=[num_params] + params_labels + nums_samples,
            outputs=params_labels + nums_samples + samples_values,
            api_name="params_change",
        )
    config_button = gr.Button("Next", variant="primary")
    capture_title = gr.Markdown("", visible=False)
    capture_caption = gr.Markdown("", visible=False)
    dataset = gr.DownloadButton(label="Generated Dataset", visible=False)
    csv = gr.DownloadButton(label="Generated Csv", visible=False)
    custom_dataset = gr.UploadButton(label="Custom Dataset", file_types=['.wav', '.flac'], visible=False)
    custom_dataset.upload(
                        fn=process_custom_dataset,
                        inputs=[experiment_name] + [custom_dataset] + [samplerate],
                        outputs=[],
                        api_name="process_custom_dataset",
                    )
    custom_csv = gr.UploadButton(label="Custom Csv", file_types=['.csv'], visible=False)
    custom_csv.upload(
                        fn=process_custom_csv,
                        inputs=[experiment_name] + [custom_csv] + [samplerate],
                        outputs=[],
                        api_name="process_custom_csv",
                    )
    audio_streams = []
    with gr.Row():
        for i in range(1, _MAX_NUM_PARAMS + 1):
            with gr.Column():
                for j in range(1, _MAX_NUM_SAMPLES + 1):
                    upload_component = gr.UploadButton(file_types=['.wav', '.flac'], visible=False)
                    audio_streams += [upload_component]
                    upload_component.upload(
                        fn=process_file,
                        inputs=[experiment_name] + [params_labels[i-1]] + [gr.Markdown(str(j), visible=False)] + [upload_component] + [samplerate],
                        outputs=[upload_component],
                        api_name="process_file",
                    )
    # The finalize button is creating the dowload and upload objects for the user to download the Dataset and upload the audio files.
    # It doesn't need to know the samples values.
    config_button.click(
        fn=finalize_config_button,
        inputs=[experiment_name] + [num_params] + [device_type] + [gain_type] + [genre_type] + [year] + [samplerate] + [is_real_hw] + params_labels + nums_samples,
        outputs=[capture_title] + [capture_caption] + [dataset] + [csv] + [custom_dataset] + [custom_csv] + audio_streams,
        api_name="finalize_config_button",
    )
    # The save button is saving the experiment configuration to a JSON file, so the user can edit it later. Here it's crucial to know
    # the samples values, since the training script will use them.
    save_button = gr.Button("Save Experiment", variant="primary")
    save_button.click(
        fn=save_experiment_button,
        inputs=[experiment_name] + [num_params] + [device_type] + [gain_type] + [genre_type] + [year] + [samplerate] + [is_real_hw] + params_labels + nums_samples + samples_values,
        outputs=[],
        api_name="save_experiment_button",
    )

def parse_settings(path="configs/snapshot_lstm16_1.json"):
    with open(path) as f:
        data = json.load(f)
        model_settings = data["model_settings"]
        loss_function_settings = data["loss_function_settings"]
        dataset_settings = data["dataset_settings"]
        metadata = data["metadata"]
    return model_settings, loss_function_settings, dataset_settings, metadata

def configure_tab():
    model_settings, loss_function_settings, dataset_settings, metadata = parse_settings()

    model_settings_keys = model_settings.keys()
    loss_function_settings_keys = loss_function_settings.keys()
    dataset_settings_keys = dataset_settings.keys()
    metadata_keys = metadata.keys()

    # Create UI controls for each section
    gr.Markdown("### Model Settings")
    model_settings_controls = [gr.Textbox(label=key, value=model_settings[key]) for key in model_settings_keys]
    gr.Markdown("### Loss Function Settings")
    loss_function_settings_controls = [gr.Textbox(label=key, value=loss_function_settings[key]) for key in loss_function_settings_keys]
    gr.Markdown("### Dataset Settings")
    dataset_settings_controls = [gr.Textbox(label=key, value=dataset_settings[key]) for key in dataset_settings_keys]
    gr.Markdown("### Metadata")
    metadata_controls = [gr.Textbox(label=key, value=metadata[key]) for key in metadata_keys]

def execute_training_script(dataset_file, training_params):
    # Parse user-defined training parameters and execute training script
    # Example:
    # model = YourPyTorchModel()
    # dataset = YourDataset(dataset_file)
    # optimizer = YourOptimizer()
    # loss_function = YourLossFunction()
    # train(model, dataset, optimizer, loss_function, training_params)
    pass

def handle_start_training(inputs):
    dataset_file = inputs["upload_dataset"].name
    training_params = inputs["training_parameters"]
    execute_training_script(dataset_file, training_params)

def train_tab():
    upload_dataset = gr.File(label="Upload Dataset")
    training_parameters = gr.Textbox(label="Training Parameters")
    start_training_button = gr.Button(value="Start Training", variant="primary")


# Starting
with gr.Blocks(title="AIDA-X Training") as app:
    gr.Markdown("## AIDA-X Training App")
    gr.Markdown("An app to prepare datasets and train PyTorch models. "
                "Recordings are taken as files; capture is done in a DAW.")

    with gr.TabItem("Dataset"):
        capture_tab()

    with gr.TabItem("Configure"):
        configure_tab()

    with gr.TabItem("Training"):
        train_tab()

    #with gr.TabItem("Audio Configuration", visible=False):
    #    audio_configuration_tab()

    app.launch(server_name="0.0.0.0")
