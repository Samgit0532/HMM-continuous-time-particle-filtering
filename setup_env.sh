
#!/bin/bash
set -e

ENV_NAME="hmm"

echo "Creating or updating Conda environment..."

if conda env list | grep -Eq "^${ENV_NAME}[[:space:]]"; then
    conda env update \
        -n "$ENV_NAME" \
        -f environment.yml \
        --prune
else
    conda env create -f environment.yml
fi

echo "Installing Jupyter kernel..."

conda run -n "$ENV_NAME" python -m ipykernel install \
    --user \
    --name "$ENV_NAME" \
    --display-name "Python (HMM)"

echo ""
echo "Installation completed successfully!"
echo ""
echo "Activate the environment with:"
echo "    conda activate hmm"
echo ""
echo "You can now open Jupyter or VS Code"
echo "and select the kernel:"
echo "    Python (HMM)"
