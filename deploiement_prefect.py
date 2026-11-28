"""Déploiement Prefect : exécution planifiée des flows."""

from prefect import serve
from prefect.client.schemas.schedules import CronSchedule

from pipeline_prefect import flow_all, flow_evaluate, flow_install, flow_train

if __name__ == "__main__":
    dep_all = flow_all.to_deployment(
        name="ml-pipeline-all",
        schedules=[CronSchedule(cron="0 2 * * *", timezone="Africa/Tunis")],
        tags=["mlops", "full-pipeline"],
    )
    dep_train = flow_train.to_deployment(
        name="ml-pipeline-train",
        tags=["mlops", "training"],
    )
    dep_evaluate = flow_evaluate.to_deployment(
        name="ml-pipeline-evaluate",
        tags=["mlops", "evaluation"],
    )
    dep_install = flow_install.to_deployment(
        name="ml-pipeline-install",
        tags=["mlops", "setup"],
    )
    serve(dep_all, dep_train, dep_evaluate, dep_install)
