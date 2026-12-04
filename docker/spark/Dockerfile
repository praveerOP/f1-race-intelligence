# Official Apache Spark image (Docker official images, Spark 3.5.8, Java 17, Python 3)
FROM spark:3.5.8-scala2.12-java17-python3-ubuntu

USER root

# Python libraries used by the driver (MLlib needs numpy, pyarrow for pandas IO,
# kafka-python for the stretch streaming producer).
COPY docker/spark/requirements.txt /tmp/requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/requirements.txt

ENV PYTHONPATH=/opt/project/src \
    PYSPARK_PYTHON=python3 \
    PYSPARK_DRIVER_PYTHON=python3

WORKDIR /opt/project
