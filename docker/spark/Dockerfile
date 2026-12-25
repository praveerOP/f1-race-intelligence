# Official Apache Spark image (Docker official images, Spark 3.5.8, Java 17, Python 3)
FROM spark:3.5.8-scala2.12-java17-python3-ubuntu

USER root

# Python libraries used by the driver (MLlib needs numpy, pyarrow for pandas IO,
# kafka-python for the stretch streaming producer).
COPY docker/spark/requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

# Bake the embedding model into the image so executors never download it.
ENV FASTEMBED_CACHE_PATH=/opt/fastembed
RUN python3 -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5')"

ENV PYTHONPATH=/opt/project/src \
    PYSPARK_PYTHON=python3 \
    PYSPARK_DRIVER_PYTHON=python3

WORKDIR /opt/project
