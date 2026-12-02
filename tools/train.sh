#!/bin/sh
# Retrain both networks from scratch and rebuild src/weights.js. About 7 minutes on an Apple-silicon Mac.
# The result is the same every time: the seed, the order of presentation and the arithmetic are fixed.
set -e
cd "$(dirname "$0")/.."
JSC=/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc
SAVE=1,2,3,5,10,20,30,40,50,60,70,80,90,100,150,200,250,300,400,500
mkdir -p data/weights
"$JSC" -m tools/train.js -- 200 500 $SAVE > data/weights/h200.txt &
"$JSC" -m tools/train.js -- 100 500 $SAVE > data/weights/h100.txt &
wait
"$JSC" -m tools/pack.js -- data/weights/h200.txt 10,20,30,50,100,150,250 data/weights/h100.txt 10,50,100,250,500 > src/weights.js
grep '^# epoch 250' data/weights/h200.txt
