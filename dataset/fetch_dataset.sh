#!/bin/bash

# Get the directory of the script
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# URL of the zip file
url="https://zenodo.org/records/7544110/files/IDMT-SMT-GUITAR_V2.zip?download=1"
zip_path="$script_dir/IDMT-SMT-GUITAR_V2.zip"
extract_path="$script_dir/IDMT-SMT-GUITAR_V2"

# Download the zip file
echo "Starting download..."
curl -L -o "$zip_path" "$url"
echo "Download complete. File saved as $zip_path"

# Extract the zip file
echo "Extracting the zip file..."
unzip "$zip_path" -d "$extract_path"
echo "Extraction complete. Files extracted to $extract_path"

# Clean up the zip file
echo "Cleaning up the zip file..."
rm "$zip_path"
echo "Removed $zip_path"

echo "Downloaded and extracted to $extract_path"
