`timescale 1ns/1ps
module argmax_pipeline(input wire clk, rst, input wire [3:0] phase, input wire [511:0] sums, output reg [3:0] prediction);
    // Registered signed reduction. Each tuple is {score,index}.
    // Ties always select the left (lower numbered) lane.
    function [35:0] win;
        input [35:0] l,r;
        begin
            win=($signed(l[35:4]) >= $signed(r[35:4])) ? l : r;
        end
    endfunction
    reg [35:0] pair [0:4];
    reg [35:0] quad [0:2];
    reg [35:0] half [0:1];
    // Registered class index is held through FINISH and OUT.
    always @(posedge clk) begin
        if(rst) prediction<=0;
        else case(phase)
            4'd12: begin
                pair[0]<=win({sums[0+:32],4'd0},{sums[32+:32],4'd1});
                pair[1]<=win({sums[64+:32],4'd2},{sums[96+:32],4'd3});
                pair[2]<=win({sums[128+:32],4'd4},{sums[160+:32],4'd5});
                pair[3]<=win({sums[192+:32],4'd6},{sums[224+:32],4'd7});
                pair[4]<=win({sums[256+:32],4'd8},{sums[288+:32],4'd9});
            end
            4'd13: begin
                quad[0]<=win(pair[0],pair[1]);
                quad[1]<=win(pair[2],pair[3]);
                quad[2]<=pair[4];
            end
            4'd14: begin
                half[0]<=win(quad[0],quad[1]);
                half[1]<=quad[2];
            end
            4'd15: prediction<=($signed(half[0][35:4]) >= $signed(half[1][35:4])) ?
                       half[0][3:0] : half[1][3:0];
            default: ;
        endcase
    end
endmodule
