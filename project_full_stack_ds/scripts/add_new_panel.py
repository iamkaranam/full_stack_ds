from evidently.sdk.models import PanelMetric
from evidently.sdk.panels import line_plot_panel,DashboardPanelPlot

from evidently.ui.workspace import RemoteWorkspace

remote_ws = RemoteWorkspace("http://127.0.0.1:8000")
print(remote_ws)

remote_project = remote_ws.search_project("project-full-stack-ds-1")[0]
print(remote_project)

remote_project.dashboard.add_panel(
    DashboardPanelPlot(
        title="Row count",
        subtitle="Total number of evaluations over time.",
        size="half",
        values=[
            PanelMetric(legend="Reference", metric="RowCount", dataset="reference"),
            PanelMetric(legend="Current", metric="RowCount", dataset="current"),
            ],
        plot_params={"plot_type": "line", "aggregation": "sum"},
    ),
    tab="My tab",
)