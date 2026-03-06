# Montreal Forced Aligner Docker Image
# Based on official MFA conda package with French models pre-installed

FROM mambaorg/micromamba:1.5.8

LABEL maintainer="WhisperTimeSync"
LABEL description="Montreal Forced Aligner with French models for word-level LRC timestamp generation"

# Set environment variables
ENV MAMBA_ROOT_PREFIX=/opt/conda
ENV PATH=$MAMBA_ROOT_PREFIX/bin:$PATH
ENV MFA_MODEL_DIR=/opt/mfa_models

# Install system dependencies
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    sox \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# Switch to mamba user
USER $MAMBA_USER
WORKDIR /home/$MAMBA_USER

# Install MFA with micromamba (faster than conda)
RUN micromamba install -y -n base -c conda-forge montreal-forced-aligner && \
    micromamba clean --all --yes

# Create model directory (as root, then change ownership)
USER root
RUN mkdir -p $MFA_MODEL_DIR && \
    chown -R $MAMBA_USER:$MAMBA_USER $MFA_MODEL_DIR
USER $MAMBA_USER

# Download French models (french_mfa)
# These are the best models for French alignment
RUN mfa model download dictionary french_mfa && \
    mfa model download acoustic french_mfa && \
    mfa model download g2p french_mfa

# Also download English models as fallback
RUN mfa model download dictionary english_us_arpa && \
    mfa model download acoustic english_us_arpa && \
    mfa model download g2p english_us_arpa

# Create working directory
RUN mkdir -p /data/input /data/output

# Set default working directory
WORKDIR /data

# Default command - show help
CMD ["mfa", "--help"]