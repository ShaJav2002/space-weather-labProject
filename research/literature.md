# Part 2 | Lab Assignment 3

Predict hourly Dst, in nT, six hours after the forecast is issued. Each input has 24 completed hourly observations and four features in this order: solar wind speed, proton density, GSM Bz and recent Dst. Each target is one number. The four models use mean squared error during training.

## Literature survey

| Paper | Dataset | Architecture and evaluation | Connection to this project |
|---|---|---|---|
| [Wang et al., Space Weather, Wiley, 2024](https://doi.org/10.1029/2024SW004002) | NASA OMNI solar wind and Dst | Hybrid deep network with an uncertainty component, evaluated against persistence at 1–4 h | Supports comparing window-based neural models against persistence |
| [Muriithi et al., Space Weather, Wiley, 2026](https://doi.org/10.1029/2026SW005065) | Historical geomagnetic Dst and Hp60 sequences with solar-wind drivers | Multitask LSTM with Dst errors evaluated globally and by regime | Supports the LSTM baseline and evaluating strong disturbances separately |
| [Intense May 2024 storm study, Atmosphere, MDPI, 2026](https://www.mdpi.com/2073-4433/17/3/302) | Hourly NASA OMNI solar-wind data for the May 2024 storm study | Artificial neural network estimates Dst, Kp and ap. Reports RMSE for each index. | Supports a simple dense neural baseline for Dst |
| [Storm-Time Dst Forecast, Space Weather, Wiley, 2026](https://doi.org/10.1029/2025SW004926) | Historical geomagnetic storm intervals and solar-wind observations | Physics-constrained storm forecast assessed at multiple lead times | Motivates auditing storm-time performance and limits of one-year validation |

The experiments use small course baselines. This recent six-hour hybrid-model paper informs the CNN and GRU choices. [CNN, GRU and LSTM Dst forecast](https://doi.org/10.11728/cjss2025.01.2024-0034)

Data source. [NASA OMNI2 hourly files](https://cdaweb.gsfc.nasa.gov/pub/data/omni/low_res_omni/) · [NASA column definitions](https://omniweb.gsfc.nasa.gov/html/ow_data.html)
