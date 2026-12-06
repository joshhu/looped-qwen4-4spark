FROM local/vllm-looped-qwen4:latest
RUN python3 -m pip install --no-cache-dir einops fla-core flash-linear-attention pyarrow datasets hf_transfer \
 || uv pip install --system einops fla-core flash-linear-attention pyarrow datasets hf_transfer
ENV PYTHONPATH=/workspace/loopedqwen-next/src:/workspace/loopedqwen-next:/workspace/loopedqwen/vllm_looped_qwen38:/workspace/loopedqwen:/workspace/loopedqwen/scripts
WORKDIR /workspace/loopedqwen
ENTRYPOINT []
