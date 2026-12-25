# Data Sources & Provenance

All factory instances are unmodified public scheduling benchmarks. On 2026-12-24 every file below was downloaded again
from its source URL and compared byte for byte with the copy in this folder: 18 of 18 identical. The URLs point to the
`master` / `main` branches, so use the SHA-256 values to detect later upstream changes.

## Job-shop instances (`data/orlib_raw/`)

Classic OR-Library JSP benchmarks, mirrored by [`tamy0612/JSPLIB`](https://github.com/tamy0612/JSPLIB).
License: the mirror has no `LICENSE` file at its root (HTTP 404), so no explicit license is recorded here.

| Instance | Source URL | Size (B) | SHA-256 | Jobs x machines |
| :--- | :--- | ---: | :--- | :--- |
| `abz5` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/abz5 | 648 | `bd8afe85d188fc3ae5c2be6a328d175a5eb4f020deab786931f18460a10849f4` | 10 x 10 |
| `ft06` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/ft06 | 350 | `fee212360082ab31d7a6f375e352dad79973e17e70da40d14fcce5400a721a1c` | 6 x 6 |
| `ft10` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/ft10 | 644 | `eff0a40841b2160661f64bfc94c77a3d02d3dcfdfab9c02bf39f7da1153891b7` | 10 x 10 |
| `la01` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/la01 | 409 | `37a1de180c912680b8a6ea4c7c86f5e273c79b47ba55720c824b1fd93d3457bc` | 10 x 5 |
| `la02` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/la02 | 409 | `dc608b07a2ce9f3e1991532d219461733c40a9265579f2d5207f232dfd7c3080` | 10 x 5 |
| `la03` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/la03 | 409 | `80d0b6b1fd833ed52999ad3cc530730fe47c3ee5b6ed1639b3b20ba0b1141190` | 10 x 5 |
| `la04` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/la04 | 409 | `7e012cda44a4f546eeffa975eefb03ca84e759a1098d6afc79aeda56ef5976df` | 10 x 5 |
| `la05` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/la05 | 409 | `e5c6b7dd42a07743704f700985d7ab214649a67455305145e0acfbda63ab4695` | 10 x 5 |
| `la06` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/la06 | 534 | `5b717141d149fe65a1957c7c7637eb486e54ee52faf5a4487ae08bdcf4398c7b` | 15 x 5 |
| `la07` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/la07 | 534 | `38ccd5252f16aada8d4aa6d987e7d042282c538cc88aa7960f6072fb3b4cf39c` | 15 x 5 |
| `la08` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/la08 | 534 | `e3a7d29d328cdfa2d7b256f8f6b3d9e4934848b389c0437d5b029920dc3cff75` | 15 x 5 |
| `la09` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/la09 | 534 | `0c1730baa9e9480efff7d062d5af5758f056a5889326d877bc7d5b43d71a2cc4` | 15 x 5 |
| `la10` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/la10 | 534 | `52b5fb10389ca6f5aecc968354febf934ef13178df145eeccc1a200a73779de6` | 15 x 5 |
| `orb01` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/orb01 | 632 | `a8cdf6a752554df23a0da2eb4f408e2811e12ec3978647499142e268b3117340` | 10 x 10 |
| `orb02` | https://raw.githubusercontent.com/tamy0612/JSPLIB/master/instances/orb02 | 628 | `387d046eb6d935dc9e72c0f2ffc1fa3952c984360761189bf66288842fee3f60` | 10 x 10 |

## Flexible job-shop instances (`data/fjsp_raw/`)

Brandimarte instances (P. Brandimarte, *Routing and Scheduling in a Flexible Job Shop by Tabu Search*, Annals of
Operations Research 41(3):157-183, 1993), mirrored by
[`SchedulingLab/fjsp-instances`](https://github.com/SchedulingLab/fjsp-instances) under the MIT License
(Copyright (c) 2022 SchedulingLab). Each operation lists its eligible machines with a duration per machine.

| Instance | Source URL | Size (B) | SHA-256 | Jobs x machines |
| :--- | :--- | ---: | :--- | :--- |
| `mk01` | https://raw.githubusercontent.com/SchedulingLab/fjsp-instances/main/brandimarte/mk01.txt | 595 | `449ada8093e03a84bf2255fa2a1673ccbc80cce7b82e855c5216533a330751ff` | 10 x 6 |
| `mk02` | https://raw.githubusercontent.com/SchedulingLab/fjsp-instances/main/brandimarte/mk02.txt | 1093 | `866c83e42be3ec3a96c6c4123e355f0b45e16d54da19a1bb21cf100cf6121bf3` | 10 x 6 |
| `mk03` | https://raw.githubusercontent.com/SchedulingLab/fjsp-instances/main/brandimarte/mk03.txt | 2425 | `0eb4b563ac5d635c0229769184ab8959f24cc78c725a1277a1e6a2d7bc7f4228` | 15 x 8 |

## Synthetic parts

The benchmarks contain only routings and durations. Everything else is **programmatically synthesized**: due dates,
weights, regions, shipping slots and penalties, inventory lots, maintenance logs, and all disruption events (machine
breakdowns, material delays, export rush orders, compound cascades, order scope changes, and clean no-conflict
advisories). The disruption of each task is recorded in `private_eval/task_spec.json` and announced in
`public_workspace/disruption_notice.md`.
