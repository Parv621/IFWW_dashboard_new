from dash import html, dcc, callback, Output, Input
import plotly.express as px
import pandas as pd
from simulation_database import simulations_database

# from CharLESForces import *
import plotly.graph_objects as go
import numpy as np
import scipy.signal
import scipy.io
from dash import State
import dash
from dash_extensions.javascript import assign as JsCode  # ✅ Correct import
from short_scripts.autocorrelation import *
from pathlib import Path
import dash_bootstrap_components as dbc


class CharLESForces:

    def __init__(self, U_ref=12.5, L_ref=0.25, rho_ref=1.2, area_ref=0.25 * 0.75):
        self.U_ref = U_ref
        self.L_ref = L_ref
        self.rho_ref = rho_ref
        self.area_ref = area_ref
        self.CTU = L_ref / U_ref
        self.drag_ref = None
        self.lift_ref = None
        self.sideforce_ref = None

    def import_forces(
        self,
        filename,
        initial_time=0,
        simulation_name="CharLES Simulation",
        legend_label=None,
    ):

        if filename == None:
            self.forces_df = pd.DataFrame(
                np.zeros((10, 4)),
                columns=["time", "CTUs", "Lift Coeff.", "Drag Coeff."],
            )
            self.forces_df["time"] = np.arange(0, 0.01, 0.01 / 10)
            self.forces_df["CTUs"] = self.forces_df["time"] / self.CTU
            self.sampling_timestep = (
                self.forces_df["time"][1] - self.forces_df["time"][0]
            )
            self.sampling_timestep_CTU = (
                self.forces_df["CTUs"][1] - self.forces_df["CTUs"][0]
            )
        else:
            print("CharLESForces:import_forces: running")
            self.simulation_name = simulation_name
            if legend_label == None:
                self.legend_label = simulation_name
            else:
                self.legend_label = legend_label

            f = open(filename, "r")
            line = 0
            list_data = []
            for x in f:
                strings = x.split(" ")
                stringss = [txt for txt in strings if txt]
                if line == 2:
                    headers = stringss[1:]
                    headers[-1] = headers[-1].strip()  # remove line break from string
                if line > 2:
                    data = stringss
                    list_data.append(data)
                line = line + 1

            Data = np.zeros((len(list_data), len(headers)))
            for i in range(len(list_data)):
                Data[i, :] = np.array(list_data[i])

            self.forces_df = pd.DataFrame(Data, columns=headers)
            self.forces_df["time"] = (
                initial_time + self.forces_df["time"] - self.forces_df["time"][0]
            )
            self.forces_df["CTUs"] = self.forces_df["time"] / self.CTU
            self.forces_df["CTUs"] = self.forces_df["CTUs"] - self.forces_df["CTUs"][0]
            self.sampling_timestep = (
                self.forces_df["time"][1] - self.forces_df["time"][0]
            )
            self.sampling_timestep_CTU = (
                self.forces_df["CTUs"][1] - self.forces_df["CTUs"][0]
            )

            non_dimensional_factor = 2 / (
                self.rho_ref * self.U_ref * self.U_ref * self.area_ref
            )
            self.forces_df["Drag Coeff."] = (
                non_dimensional_factor * self.forces_df["f-total-x"]
            )
            self.forces_df["Lift Coeff."] = (
                non_dimensional_factor * self.forces_df["f-total-z"]
            )
            self.forces_df["Pressure Drag Coeff."] = (
                non_dimensional_factor * self.forces_df["f-p-x"]
            )
            self.forces_df["Pressure Lift Coeff."] = (
                non_dimensional_factor * self.forces_df["f-p-z"]
            )
            self.forces_df["Viscous Drag Coeff."] = (
                non_dimensional_factor * self.forces_df["f-visc-x"]
            )
            self.forces_df["Viscous Lift Coeff."] = (
                non_dimensional_factor * self.forces_df["f-visc-z"]
            )

            print("CharLESForces:import_forces: finished")


class NektarForces:

    def __init__(self, U_ref=12.5, L_ref=0.25, rho_ref=1.2, area_ref=0.25 * 0.75):
        self.U_ref = U_ref
        self.L_ref = L_ref
        self.rho_ref = rho_ref
        self.area_ref = area_ref
        self.CTU = L_ref / U_ref
        self.drag_ref = None
        self.lift_ref = None
        self.sideforce_ref = None

    def import_forces(
        self,
        filename,
        initial_time=0,
        simulation_name="Nektar Simulation",
        legend_label=None,
    ):

        if filename == None:
            self.forces_df = pd.DataFrame(
                np.zeros((2, 4)), columns=["time", "CTUs", "Lift Coeff.", "Drag Coeff."]
            )
            self.forces_df["time"][1] = 0.001
            self.forces_df["CTUs"][1] = self.forces_df["time"][1] / self.CTU
            self.sampling_timestep = (
                self.forces_df["time"][1] - self.forces_df["time"][0]
            )
            self.sampling_timestep_CTU = (
                self.forces_df["CTUs"][1] - self.forces_df["CTUs"][0]
            )
        elif type(filename) == list:
            print("list type")
            self.simulation_name = simulation_name
            if legend_label == None:
                self.legend_label = simulation_name
            else:
                self.legend_label = legend_label

            for file in filename:
                forces_df = pd.read_csv(file)
                forces_df.rename(
                    columns={
                        "time_norm": "CTUs",
                        "coef_lift": "Lift Coeff.",
                        "coef_drag": "Drag Coeff.",
                    },
                    inplace=True,
                )

                self.sampling_timestep = forces_df["time"][1] - forces_df["time"][0]
                self.sampling_timestep_CTU = forces_df["CTUs"][1] - forces_df["CTUs"][0]

                forces_df["time"] = (
                    initial_time + forces_df["time"] - forces_df["time"][0]
                )
                forces_df["CTUs"] = forces_df["CTUs"] - forces_df["CTUs"][0]

                if file == filename[0]:
                    self.forces_df = forces_df
                else:
                    # self.forces_df = self.forces_df + forces_df
                    self.forces_df.add(forces_df)

        else:
            self.simulation_name = simulation_name
            if legend_label == None:
                self.legend_label = simulation_name
            else:
                self.legend_label = legend_label

            self.forces_df = pd.read_csv(filename)
            self.forces_df.rename(
                columns={
                    "time_norm": "CTUs",
                    "coef_lift": "Lift Coeff.",
                    "coef_drag": "Drag Coeff.",
                },
                inplace=True,
            )

            self.sampling_timestep = (
                self.forces_df["time"][1] - self.forces_df["time"][0]
            )
            self.sampling_timestep_CTU = (
                self.forces_df["CTUs"][1] - self.forces_df["CTUs"][0]
            )

            self.forces_df["time"] = (
                initial_time + self.forces_df["time"] - self.forces_df["time"][0]
            )
            self.forces_df["CTUs"] = self.forces_df["CTUs"] - self.forces_df["CTUs"][0]

        try:
            self.forces_df.rename(
                columns={
                    "coef_drag_p": "Pressure Drag Coeff.",
                    "coef_drag_v": "Viscous Drag Coeff.",
                    "coef_lift_p": "Pressure Lift Coeff.",
                    "coef_lift_v": "Viscous Lift Coeff.",
                },
                inplace=True,
            )
        except:
            pass


layout = html.Div(
    [
        html.H3("Forces Analysis"),
        html.Div(
            [
                # Controls column (30%)
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div(
                                    "Select PID:",
                                    style={"marginRight": "10px", "fontWeight": "bold"},
                                ),
                                dcc.Dropdown(
                                    [
                                        "ifw_total",
                                        "fw_wheel",
                                        "ifw_mainplane",
                                        "ifw_flap1",
                                        "ifw_flap2",
                                        "ifw_endplate",
                                        "ifw_support",
                                        "ifw_pod",
                                    ],
                                    "ifw_total",
                                    id="dropdown-selection-pid",
                                    persistence=True,  # ✅ enable state saving
                                    persistence_type="session",  # 'local', 'session', or 'memory'
                                    style={"width": "100%", "marginBottom": "20px"},
                                ),
                            ]
                        ),
                        html.Div(
                            [
                                dcc.Dropdown(
                                    [
                                        "Drag Coeff.",
                                        "Lift Coeff.",
                                        "Side Force Coeff.",
                                        "Pressure Drag Coeff.",
                                        "Pressure Lift Coeff.",
                                        "Viscous Drag Coeff.",
                                        "Viscous Lift Coeff.",
                                        "f-p-x",
                                        "f-p-y",
                                        "f-p-z",
                                        "f-visc-x",
                                        "f-visc-y",
                                        "f-visc-z",
                                    ],
                                    "Drag",
                                    id="dropdown-selection-forces-type",
                                    persistence=True,  # ✅ enable state saving
                                    persistence_type="session",  # 'local', 'session', or 'memory'
                                    style={"width": "100%", "marginBottom": "20px"},
                                )
                            ]
                        ),
                        html.Div(
                            [
                                html.Label("Select Averaging Start Time [%]"),
                                dcc.Slider(
                                    id="averaging-start-slider",
                                    persistence=True,  # ✅ enable state saving
                                    persistence_type="session",  # 'local', 'session', or 'memory'
                                    min=0,
                                    max=100,
                                    step=1,
                                    value=0,
                                    tooltip={"always_visible": True},
                                    marks=None,
                                ),
                            ],
                            style={"width": "100%"},
                        ),
                        html.Div(
                            html.Button(
                                "Update Plots",
                                id="update-button",
                                n_clicks=0,
                                style={"padding": "10px 20px"},
                            ),
                            style={"textAlign": "center", "marginTop": "20px"},
                        ),
                    ],
                    style={
                        "width": "30%",
                        "padding": "10px",
                        "boxSizing": "border-box",
                        "border": "1px solid black",
                    },
                ),
                # Graph column (70%)
                html.Div(
                    [dcc.Graph(id="forces-graph1")],
                    style={
                        "width": "100%",
                        "padding": "10px",
                        "boxSizing": "border-box",
                        "border": "1px solid black",
                    },
                ),
            ],
            style={"display": "flex", "flexDirection": "row", "width": "100%"},
        ),
        html.Div(
            [
                dcc.Store(id="stored-forces-graph2-fig"),
                html.Div(
                    [dcc.Graph(id="forces-graph4")],
                    style={"flex": 1, "border": "1px solid black", "padding": "10px"},
                ),
                html.Div(
                    [
                        dcc.Graph(id="forces-graph2"),
                        dbc.Modal(
                            [
                                dbc.ModalHeader("Popup Plot"),
                                dbc.ModalBody(dcc.Graph(id="popup-graph")),
                            ],
                            id="popup-modal",
                            size="xl",
                            is_open=False,
                            centered=True,
                            backdrop="static",
                        ),
                    ],
                    style={"flex": 1, "border": "1px solid black", "padding": "10px"},
                ),
                html.Div(
                    [dcc.Graph(id="forces-graph3")],
                    style={"flex": 1, "border": "1px solid black", "padding": "10px"},
                ),
            ],
            style={"display": "flex", "gap": "10px"},
        ),
    ]
)


@callback(
    Output("popup-modal", "is_open"),
    Output("popup-graph", "figure"),
    Input("forces-graph2", "clickData"),
    State("popup-modal", "is_open"),
    State("stored-forces-graph2-fig", "data"),  # ← Add this line
)
def display_modal(click_data, is_open, stored_fig):
    print("clicking")
    if click_data:
        # print("aff")
        # new_fig = px.scatter(x=[1, 2, 3], y=[4, 5, 6])
        return True, stored_fig
    return is_open, dash.no_update


# Example callback (if needed)
@callback(
    Output("forces-graph1", "figure"),
    Output("forces-graph2", "figure"),
    Output("forces-graph3", "figure"),
    Output("forces-graph4", "figure"),
    Output("stored-forces-graph2-fig", "data"),  # Add this line
    Input("update-button", "n_clicks"),  # Only trigger on button click
    State("dropdown-selection-list-simulations", "value"),
    State("dropdown-selection-pid", "value"),
    State("dropdown-selection-forces-type", "value"),
    State("averaging-start-slider", "value"),
)
def update_forces_graph(n_clicks, list_sim_name, pid, forces_type, start_avg_time):
    if n_clicks == 0:
        # Prevent update on initial load
        raise dash.exceptions.PreventUpdate
    print()
    print("Start Importing forces datasets")
    fig1 = go.Figure()
    fig2 = go.Figure()
    fig3 = go.Figure()
    fig4 = go.Figure()
    for i in range(len(list_sim_name)):
        sim_name = list_sim_name[i]
        simulation_path = simulations_database.loc[
            simulations_database["SimulationName"] == sim_name
        ].iloc[0]["Path"]
        solver = simulations_database.loc[
            simulations_database["SimulationName"] == sim_name
        ].iloc[0]["Solver"]
        area_ref = simulations_database.loc[
            simulations_database["SimulationName"] == sim_name
        ].iloc[0]["area_ref"]
        if solver == "CharLES":
            filename = simulation_path + "/forces/" + pid + ".dat"
            if Path(filename).is_file() == False:  # if file doesn't exist then
                if pid == "ifw_total":
                    filename = simulation_path + "/forces/fw.dat"
                else:
                    print("pid not available")
                    filename = None

            forcesdataset = CharLESForces(
                U_ref=12.5, L_ref=0.25, rho_ref=1.2, area_ref=area_ref
            )
            forcesdataset.import_forces(
                filename,
                initial_time=0,
                simulation_name="CharLES Simulation",
                legend_label=None,
            )
        elif solver == "Nektar++":
            if pid == "ifw_total":
                filename = (
                    simulation_path + "/forces/forces_split/FWING_TOTAL_forces.csv"
                )
            elif pid == "fw_wheel":
                filename = simulation_path + "/forces/forces_split/LWF_TOTAL_forces.csv"
            elif pid == "ifw_mainplane":
                filename = (
                    simulation_path + "/forces/forces_split/LFW_fia_mp_forces.csv"
                )
            elif pid == "ifw_flap1":
                filename = (
                    simulation_path + "/forces/forces_split/LFW_element_1_forces.csv"
                )
            elif pid == "ifw_flap2":
                filename = [
                    simulation_path + "/forces/forces_split/LFW_element_2_forces.csv",
                    simulation_path + "/forces/forces_split/LFW_element_4_forces.csv",
                ]
                # filename = None
            elif pid == "ifw_pod":
                filename = (
                    simulation_path + "/forces/forces_split/LNB_nosebox_forces.csv"
                )
            elif pid == "ifw_support":
                filename = (
                    simulation_path + "/forces/forces_split/LNB_hanger_forces.csv"
                )
            elif pid == "ifw_endplate":
                filename = (
                    simulation_path + "/forces/forces_split/LFW_endplate_forces.csv"
                )
            else:
                print("other PID data not available for nektar++")
                filename = None
            forcesdataset = NektarForces(
                U_ref=1, L_ref=0.25, rho_ref=1.2, area_ref=area_ref
            )
            forcesdataset.import_forces(
                filename,
                initial_time=0,
                simulation_name="Nektar Simulation",
                legend_label=None,
            )
        else:
            print("not implemented for Fidelity DES")

        print("Finished importing forces data for simulation", sim_name)
        data_forces = forcesdataset.forces_df
        print(forces_type in data_forces.keys())
        if forces_type in data_forces.keys():
            data = data_forces[forces_type]
        else:
            data = 0 * data_forces["CTUs"]

        start_avg_index = 0  # TO DO
        mean_ = np.mean(data[start_avg_index:])
        std_ = np.std(data[start_avg_index:])
        max_ = np.max(data[start_avg_index:])
        min_ = np.min(data[start_avg_index:])
        spread = max_ - min_

        ##line plot
        fig1.add_trace(
            go.Scatter(x=data_forces["CTUs"], y=data, mode="lines", name=sim_name)
        )

        ## spectrum plot
        # (strouhal, S)   = scipy.signal.periodogram(data, 1/forcesdataset.sampling_timestep, scaling ='density')
        (strouhal, S) = scipy.signal.welch(
            data, 1 / forcesdataset.sampling_timestep_CTU, nperseg=int(len(data) / 3)
        )
        fig2.add_trace(go.Scatter(x=strouhal[1:], y=S[1:], mode="lines", name=sim_name))

        ## histogram
        # points = np.linspace(min_,max_,100)
        fig3.add_trace(
            go.Histogram(
                x=data, histnorm="probability density", nbinsx=100, name=sim_name
            )
        )

        ## autocorrelation
        length = len(data)
        if length > 100000:
            skip = 10
            lags = range(0, int(len(data) / 10), skip)
        else:
            skip = 2
            lags = range(
                0, int(len(data)), skip
            )  # these hyperparameters can be changed to make the computation run faster

        acorr = autocorr(data)
        fig4.add_trace(
            go.Scatter(x=data_forces["CTUs"], y=acorr, mode="lines", name=sim_name)
        )

    print("Finished Importing forces dataset")

    fig1.update_layout(
        xaxis=dict(title="CTUs [-]", anchor="y"), yaxis=dict(title=forces_type)
    )

    fig2.update_layout(
        xaxis=dict(type="log", title="Strouhal [-]", anchor="y"),
        yaxis=dict(
            type="log",
            title="Power spectral density",
            tickformat=".1e",
            exponentformat="e",
            showexponent="all",
        ),
    )

    fig3.update_layout(
        yaxis=dict(title="Prob. Density", anchor="y"), xaxis=dict(title=forces_type)
    )

    fig4.update_layout(
        yaxis=dict(title="Autocorrelation", anchor="y"),
        xaxis=dict(title="Time Lag [CTUs]"),
    )

    # fig = px.line(x=[1,2,3], y=[1,2,3])

    return fig1, fig2, fig3, fig4, fig2
