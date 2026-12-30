# Source this file in the Vivado Tcl Console using its full path.
set genzed_root [file dirname [file normalize [info script]]]
set genzed_runner [file join $genzed_root run_cosim.py]
if {[catch {exec python $genzed_runner --gui 2>@1} genzed_log]} {
    puts $genzed_log
    error "GenZed co-simulation failed. Check Python and Vivado command PATH."
}
puts $genzed_log
