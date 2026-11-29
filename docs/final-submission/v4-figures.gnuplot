# Run from docs/final-submission with gnuplot v4-figures.gnuplot.
# Sources: ../../runs/v4/finger-frame-train-admission/admission-summary.json
# and ../V4_TRAIN_ADMISSION_REVIEW.md (first causal failures).
set encoding utf8
set terminal pdfcairo size 6.4in,3.2in font ",11"
set output 'v4-admission.pdf'
set title 'V4 frozen TRAIN admission · independently verified'
set ylabel 'Episode count'
set yrange [0:10]
set key outside top center horizontal
set style data histograms
set style histogram clustered gap 1
set style fill solid 0.85 border -1
plot '-' using 2:xtic(1) title 'Verified' lc rgb '#1d766e', '-' using 2 title 'Attempted' lc rgb '#62738a'
Clear 4
Cluttered 3
Reach-limited 0
e
Clear 9
Cluttered 9
Reach-limited 6
e
set output 'v4-failures.pdf'
set title 'V4 frozen TRAIN admission · first causal failure'
set ylabel 'Episode count'
set key off
set yrange [0:8]
set xtics rotate by -18
set bmargin 5
plot '-' using 2:xtic(1) lc rgb '#366292'
"Live table" 7
"Endpoint IK" 6
"Post-release" 2
"Waypoint IK" 1
"Unresolved" 1
e
unset output
