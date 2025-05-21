
from evidently.ui.workspace import RemoteWorkspace

remote_ws = RemoteWorkspace("http://127.0.0.1:8000")
print(remote_ws)

new_project = remote_ws.create_project("project-full-stack-ds-1")
print(new_project)

