FROM gpu_base

WORKDIR /app

# dist/ is mounted for this step only: a COPY would keep the wheel in a layer even after an rm.
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=dist,target=/tmp/wheels \
    set -- /tmp/wheels/*.whl && \
    { [ "$#" -eq 1 ] && [ -f "$1" ] || { echo "expected exactly one wheel in dist/, found: $*" >&2; exit 1; }; } && \
    python -m pip install \
        "pip @ https://files.pythonhosted.org/packages/3f/06/3e4420302363fbb71be3c7f35ce042f54bfca330e3e66b3a2e3c4cca579f/pip-26.2.2-py3-none-any.whl#sha256=fd7f4dfa8190e014013b9f08f3e973f4e4c26ffd179a204895533a7254813a70" && \
    python -m pip install "certifi>=2026.10.19" "$1[server,local-gpu,openai,replicate,lineage]"
# The argus-iris tenant manifest, where argus-cortex looks for it (#118).
COPY gpu-tenant.yaml /app/gpu-tenant.yaml

# Run unprivileged (uid/gid 1000, the usual first host user, so bind-mounted caches and the image
# library stay writable without a chown). Caches live under HOME; mount them at /home/lens/.cache/*.
RUN groupadd --gid 1000 lens && useradd --uid 1000 --gid 1000 --create-home --home-dir /home/lens lens \
    && mkdir -p /home/lens/.cache && chown -R lens:lens /home/lens
ENV HOME=/home/lens
USER lens

EXPOSE 8080
CMD ["argus-lens", "serve", "--host", "0.0.0.0", "--port", "8080", "--cors"]
