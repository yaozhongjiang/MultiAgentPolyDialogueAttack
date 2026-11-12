FROM continuumio/miniconda3

WORKDIR /app

COPY environment.yml .
COPY requirements.txt .

RUN conda create -n mas python=3.11 -y \
    && /bin/bash -c "source activate mas \
    && pip install --upgrade pip \
    && pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu124"

SHELL ["conda", "run", "--no-capture-output", "-n", "mas", "/bin/bash", "-c"]

COPY . ./MultiAgentPolyDialogueAttack
