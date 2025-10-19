
from __future__ import annotations

import pendulum
import os
import sys

from datetime import datetime, timedelta

from airflow.models.dag import DAG
from airflow.operators.python import PythonOperator

# Add the project root to the Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_processing_bronze_table import (
    process_bronze_loan_table,
    process_bronze_clickstream_table,
    process_bronze_attributes_table,
    process_bronze_financials_table,
)
from utils.data_processing_silver_table import (
    process_silver_loan_table,
    process_silver_clickstream_table,
    process_silver_attributes_table,
    process_silver_financials_table,
)
from utils.data_processing_gold_table import (
    process_labels_gold_table,
    process_fts_gold_engag_table,
    process_fts_gold_cust_risk_table,
)

from pyspark.sql import SparkSession

def get_spark_session():
    return SparkSession.builder.appName("DataPipeline").getOrCreate()

# Define a wrapper function for each task to handle Spark session management
def bronze_loan_wrapper(**kwargs):
    spark = get_spark_session()
    process_bronze_loan_table(kwargs['ds'], '/opt/airflow/data/bronze/lms/', spark)
    spark.stop()

def bronze_clickstream_wrapper(**kwargs):
    spark = get_spark_session()
    process_bronze_clickstream_table(kwargs['ds'], '/opt/airflow/data/bronze/clks/', spark)
    spark.stop()

def bronze_attributes_wrapper(**kwargs):
    spark = get_spark_session()
    process_bronze_attributes_table(kwargs['ds'], '/opt/airflow/data/bronze/attr/', spark)
    spark.stop()

def bronze_financials_wrapper(**kwargs):
    spark = get_spark_session()
    process_bronze_financials_table(kwargs['ds'], '/opt/airflow/data/bronze/fin/', spark)
    spark.stop()

def silver_loan_wrapper(**kwargs):
    spark = get_spark_session()
    process_silver_loan_table(kwargs['ds'], '/opt/airflow/data/bronze/lms/', '/opt/airflow/data/silver/lms/', spark)
    spark.stop()

def silver_clickstream_wrapper(**kwargs):
    spark = get_spark_session()
    process_silver_clickstream_table(kwargs['ds'], '/opt/airflow/data/bronze/clks/', '/opt/airflow/data/silver/clks/', spark)
    spark.stop()

def silver_attributes_wrapper(**kwargs):
    spark = get_spark_session()
    process_silver_attributes_table(kwargs['ds'], '/opt/airflow/data/bronze/attr/', '/opt/airflow/data/silver/attr/', spark)
    spark.stop()

def silver_financials_wrapper(**kwargs):
    spark = get_spark_session()
    process_silver_financials_table(kwargs['ds'], '/opt/airflow/data/bronze/fin/', '/opt/airflow/data/silver/fin/', spark)
    spark.stop()

def gold_labels_wrapper(**kwargs):
    spark = get_spark_session()
    process_labels_gold_table(kwargs['ds'], '/opt/airflow/data/silver/lms/', '/opt/airflow/data/gold/label_store/', spark, dpd=30, mob=3)
    spark.stop()

def gold_engagement_wrapper(**kwargs):
    spark = get_spark_session()
    process_fts_gold_engag_table(kwargs['ds'], '/opt/airflow/data/silver/clks/', '/opt/airflow/data/gold/ft_store/', spark)
    spark.stop()

def gold_cust_risk_wrapper(**kwargs):
    spark = get_spark_session()
    process_fts_gold_cust_risk_table(kwargs['ds'], '/opt/airflow/data/silver/fin/', '/opt/airflow/data/gold/ft_store/', spark)
    spark.stop()

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2024, 12, 1)

with DAG(
    "loan_default_prediction",
    default_args=default_args,
    start_date=START_DATE,
    end_date=END_DATE,
    schedule_interval='0 0 1 * *',
    catchup=True,
) as dag:
    # Bronze Layer
    bronze_loan_task = PythonOperator(
        task_id="bronze_loan", python_callable=bronze_loan_wrapper
    )
    bronze_clickstream_task = PythonOperator(
        task_id="bronze_clickstream", python_callable=bronze_clickstream_wrapper
    )
    bronze_attributes_task = PythonOperator(
        task_id="bronze_attributes", python_callable=bronze_attributes_wrapper
    )
    bronze_financials_task = PythonOperator(
        task_id="bronze_financials", python_callable=bronze_financials_wrapper
    )

    # Silver Layer
    silver_loan_task = PythonOperator(
        task_id="silver_loan", python_callable=silver_loan_wrapper
    )
    silver_clickstream_task = PythonOperator(
        task_id="silver_clickstream", python_callable=silver_clickstream_wrapper
    )
    silver_attributes_task = PythonOperator(
        task_id="silver_attributes", python_callable=silver_attributes_wrapper
    )
    silver_financials_task = PythonOperator(
        task_id="silver_financials", python_callable=silver_financials_wrapper
    )

    # Gold Layer
    gold_labels_task = PythonOperator(
        task_id="gold_labels", python_callable=gold_labels_wrapper
    )
    gold_engagement_task = PythonOperator(
        task_id="gold_engagement", python_callable=gold_engagement_wrapper
    )
    gold_cust_risk_task = PythonOperator(
        task_id="gold_customer_risk", python_callable=gold_cust_risk_wrapper
    )

    # Set dependencies
    bronze_loan_task >> silver_loan_task
    bronze_clickstream_task >> silver_clickstream_task
    bronze_attributes_task >> silver_attributes_task
    bronze_financials_task >> silver_financials_task

    silver_loan_task >> gold_labels_task
    silver_clickstream_task >> gold_engagement_task
    silver_financials_task >> gold_cust_risk_task