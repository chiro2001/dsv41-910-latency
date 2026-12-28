ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG BASE_IMAGE
ARG SOC
ARG KERNELS=1
ARG NZ8=0
ARG NZ5=0
ARG STREAM_EP=0
ARG SHARE8=0
ARG BOUNDARY=0
ARG PAGED=0
ARG DUAL=0
ARG REUSE=0
ARG CORE=0
ARG BUILD_JOBS=6
WORKDIR /opt/dsv41
# Keep revision, runtime patches and benchmark scripts out of the compiler cache key.
# host.context supplies only allowlisted files, including all native source directories.
COPY env/ env/
COPY moe/ moe/
COPY mhc/ mhc/
COPY qkv/ qkv/
COPY attention/ attention/
COPY probes/ probes/
COPY deploy/ascend/inside.sh deploy/ascend/build910.py deploy/ascend/
RUN bash deploy/ascend/inside.sh build "$KERNELS" "$NZ8" "$NZ5" "$STREAM_EP" "$SHARE8" "$BOUNDARY" "$PAGED" "$DUAL" "$REUSE" "$CORE"
COPY runner/ runner/
COPY deploy/ascend/ deploy/ascend/
COPY LICENSE LICENSE
ARG REVISION
LABEL io.dsv41.tail=${CORE}
LABEL io.dsv41.weights-v2=1
LABEL io.dsv41.core=${CORE}
LABEL io.dsv41.ep-grid=${CORE}
LABEL io.dsv41.ep-overlap=${CORE}
LABEL io.dsv41.tp-overlap=${CORE}
LABEL io.dsv41.record-routes=1
LABEL io.dsv41.rank-trace=1
LABEL io.dsv41.hccl-mode=1
LABEL io.dsv41.hidden-sum=1
LABEL io.dsv41.hccl-deterministic=1
LABEL io.dsv41.reuse=${REUSE}
LABEL io.dsv41.shared-add=${SHARE8} io.dsv41.inverse=${PAGED} io.dsv41.sparse=${PAGED} io.dsv41.paged=${PAGED} io.dsv41.dual=${DUAL}
LABEL io.dsv41.boundary=${BOUNDARY}
LABEL io.dsv41.share8=${SHARE8} io.dsv41.wkv=${SHARE8}
LABEL io.dsv41.base=${BASE_IMAGE} org.opencontainers.image.revision=${REVISION} io.dsv41.soc=${SOC} io.dsv41.kernels=${KERNELS} io.dsv41.nz8=${NZ8} io.dsv41.nz5=${NZ5} io.dsv41.stream-ep=${STREAM_EP}
LABEL io.dsv41.diagnose=1 io.dsv41.operators=1 io.dsv41.aux=1
# Preserve the base image's CANN initialization.
CMD ["bash","deploy/ascend/inside.sh","help"]
