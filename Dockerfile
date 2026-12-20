# IRL-Task-Sequencing (ICRA 2023) -- headless replication image
#
# Build:  docker build -t osrr/rros-lab__irl-task-sequencing:demo .
# Run:    docker run --rm --cpus=3 osrr/rros-lab__irl-task-sequencing:demo
#
# The default command (docker/run_demo.sh -> docker/demo.py) copies the
# repository to a temporary folder and runs, on the bundled synthetic dataset
# (D_syn), feature interaction coverage for the tool sets of Table I and an
# evaluation of the published performance weights (about 5 min). More stages:
#   docker run --rm --cpus=3 osrr/rros-lab__irl-task-sequencing:demo \
#       /opt/irl-task-sequencing/docker/run_demo.sh table1 eval train
# adds the max-margin IRL training (~45 min); "effort" adds the effort-based
# stage (hours). Set IRL_OUT to keep outputs, IRL_SEED for the seed.
# It ends with "[demo] RESULT: PASS|FAIL". CPU only.
FROM python:3.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg \
    MAKEFLAGS=-j3

# Package versions of the paper's era (early 2023).
RUN pip install --no-cache-dir \
        numpy==1.24.4 scipy==1.10.1 pandas==1.5.3 \
        matplotlib==3.7.5 seaborn==0.12.2

COPY . /opt/irl-task-sequencing
RUN chmod 0755 /opt/irl-task-sequencing/docker/*.sh /opt/irl-task-sequencing/docker/*.py \
    && useradd --create-home --uid 1000 irl

USER irl
WORKDIR /home/irl
CMD ["/opt/irl-task-sequencing/docker/run_demo.sh"]
