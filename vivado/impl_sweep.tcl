# Implementation sweep: synth once, then implement every row of $sweep in parallel.
# Usage: vivado -mode batch -source vivado/impl_sweep.tcl -tclargs <path/to/project.xpr>

# RQS reference runs
set rqs_sources {
    end  impl_ExtraNetDelay_high
    def  impl_Default
}

# Sweep rows
set sweep {
    {name        opt      place               phys_opt                      route                 post_route         rqs}
    {pr_only     Default  ExtraNetDelay_high  Default                       Default               AggressiveExplore  -}
    {rt_AE       Default  ExtraNetDelay_high  Default                       AggressiveExplore     AggressiveExplore  -}
    {rt_CLB      Default  ExtraNetDelay_high  Default                       AlternateCLBRouting   AggressiveExplore  -}
    {rt_Skew     Default  ExtraNetDelay_high  Default                       AdvancedSkewModeling  AggressiveExplore  -}
    {po_AE       Default  ExtraNetDelay_high  AggressiveExplore             AggressiveExplore     AggressiveExplore  -}
    {po_Hold     Default  ExtraNetDelay_high  ExploreWithAggressiveHoldFix  AggressiveExplore     AggressiveExplore  -}
    {op_Explore  Explore  ExtraNetDelay_high  AggressiveExplore             AggressiveExplore     AggressiveExplore  -}
    {a2_AE       Default  Auto_2              AggressiveExplore             AggressiveExplore     AggressiveExplore  -}
    {rqs_end     Default  ExtraNetDelay_high  Default                       Default               AggressiveExplore  end}
    {rqs_end_AE  Default  ExtraNetDelay_high  AggressiveExplore             AggressiveExplore     AggressiveExplore  end}
    {rqs_def_AE  Default  ExtraNetDelay_high  AggressiveExplore             AggressiveExplore     AggressiveExplore  def}
}
set max_jobs 0

# ---------------------------------------------------------------------------
set xpr [file normalize [lindex $argv 0]]
if {![file exists $xpr]} { error "project not found: $xpr" }
set runs_dir [file join [file dirname $xpr] "[file rootname [file tail $xpr]].runs"]
set rqs_dir  [file join [file dirname [file normalize [info script]]] rqs]
file mkdir $rqs_dir

# --- Phase 1: QoR suggestions from the reference runs ---
foreach {key ref} $rqs_sources {
    set out [file join $rqs_dir $key.rqs]
    set dcps [glob -nocomplain [file join $runs_dir $ref *_routed.dcp]]
    if {[llength $dcps] == 0} {
        if {![file exists $out]} {
            error "RQS '$key': no $out, and no *_routed.dcp in [file join $runs_dir $ref] to generate it from"
        }
        puts "RQS '$key': reference checkpoint gone, reusing $out"
        continue
    }
    if {[llength $dcps] != 1} {
        error "RQS '$key': expected one *_routed.dcp in [file join $runs_dir $ref], found [llength $dcps]"
    }
    set dcp [lindex $dcps 0]
    if {[file exists $out] && [file mtime $out] >= [file mtime $dcp]} {
        puts "RQS '$key': reusing $out"
        continue
    }
    puts "RQS '$key': generating from $dcp"
    open_checkpoint $dcp
    report_qor_suggestions -max_paths 200 -file [file join $rqs_dir $key.rpt]
    write_qor_suggestions -force $out
    close_design
}

# --- Phase 2: synth ---
open_project $xpr

reset_run synth_1
launch_runs synth_1 -jobs 8
wait_on_run synth_1

# --- Phase 2b: congestion-risk reports of the synthesized netlist ---
set rpt_dir [file join [file dirname [file normalize [info script]]] reports]
file mkdir $rpt_dir
open_run synth_1
report_qor_assessment                          -file [file join $rpt_dir synth_qor_assessment.rpt]
report_design_analysis -complexity -hierarchical_depth 4 -rent_greater_than 0 \
    -instances_greater_than 500 -av_fanout_greater_than 0 -file [file join $rpt_dir synth_complexity.rpt]
report_high_fanout_nets -max_nets 50           -file [file join $rpt_dir synth_high_fanout.rpt]
report_utilization -hierarchical -hierarchical_depth 4 -file [file join $rpt_dir synth_util_hier.rpt]
close_design
puts "Pre-implementation congestion-risk reports written to $rpt_dir"

# --- Phase 3: implementation runs ---
set runs {}
foreach row [lrange $sweep 1 end] {
    lassign $row name opt place phys route post rqs
    set r impl_sw_$name
    catch {delete_runs $r}
    create_run $r -parent_run synth_1 -flow {Vivado Implementation 2025} -strategy {Vivado Implementation Defaults}
    set r [get_runs $r]
    set_property STEPS.OPT_DESIGN.ARGS.DIRECTIVE      $opt   $r
    set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE    $place $r
    set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE $phys  $r
    set_property STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE    $route $r
    if {$post ne "None"} {
        set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true $r
        set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE $post $r
    }
    if {$rqs ne "-"} {
        if {![dict exists $rqs_sources $rqs]} { error "row $name: unknown rqs key '$rqs'" }
        set_property RQS_FILES [file join $rqs_dir $rqs.rqs] $r
    }
    lappend runs $r
}

set jobs [expr {$max_jobs > 0 ? $max_jobs : [llength $runs]}]
launch_runs $runs -jobs $jobs
foreach r $runs { catch {wait_on_run $r} }

puts [format "\n%-24s %-34s %9s %10s %9s" run status WNS TNS WHS]
foreach r $runs {
    puts [format "%-24s %-34s %9s %10s %9s" $r [get_property STATUS $r] \
        [get_property STATS.WNS $r] [get_property STATS.TNS $r] [get_property STATS.WHS $r]]
}
