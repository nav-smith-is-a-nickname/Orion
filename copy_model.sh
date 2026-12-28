#!/bin/bash
git clone https://github.com/nav-smith-is-a-nickname/Orion
cat "$(ls ./Orion/model.pt_shards | tr ' ' '\n' | sort -n)" > ./model.pt