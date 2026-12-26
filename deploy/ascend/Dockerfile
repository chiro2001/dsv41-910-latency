ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG SOC
ARG REVISION
ARG KERNELS=1
ARG NZ8=0
LABEL io.dsv41.base=${BASE_IMAGE} org.opencontainers.image.revision=${REVISION} io.dsv41.soc=${SOC} io.dsv41.kernels=${KERNELS} io.dsv41.nz8=${NZ8}
WORKDIR /opt/dsv41
COPY . /opt/dsv41/
RUN bash deploy/ascend/inside.sh build "$KERNELS" "$NZ8"
# Preserve the base image's CANN initialization.
CMD ["bash","deploy/ascend/inside.sh","help"]
