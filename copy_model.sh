#!/bin/bash
cat "$(ls ./Orion/*_shards | tr ' ' '\n' | sort -n)" > ./model.pt