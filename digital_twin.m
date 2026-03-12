clc;
clear;
close all;

%% ==========================================================
% INDUSTRIAL AI HYBRID DIGITAL TWIN
% DATASET DRIVEN SENSOR STREAM + DASHBOARD EXPORT
% ==========================================================

disp("Starting Industrial Digital Twin Visualization...");

%% ==========================================================
% LOAD DATASET
%% ==========================================================

dataset = readtable("C:\Users\MANOKIRUTHIKA\OneDrive\Desktop\fusion_drill\Final_Industrial_Pillar_Drill_Dataset.xlsx");

row_index = 1;

%% ==========================================================
% STL PATH
%% ==========================================================

modelsPath = 'C:\Users\MANOKIRUTHIKA\OneDrive\Desktop\fusion_drill\static\models';

machinePath = fullfile(modelsPath,'machine_body.STL');
drillPath   = fullfile(modelsPath,'Drill_Bit.STL');

if ~isfile(machinePath)
    error("Machine body STL not found.");
end

if ~isfile(drillPath)
    error("Drill bit STL not found.");
end

%% ==========================================================
% CREATE FIGURE
%% ==========================================================

fig = figure('Name','Industrial AI Hybrid Digital Twin',...
             'Color',[0.08 0.08 0.08]);

axis equal off
axis vis3d
view(3)
hold on

camlight('headlight')
camlight left
camlight right
lighting gouraud
material metal

%% ==========================================================
% LOAD MACHINE BODY (REALISTIC METAL COLOR)
%% ==========================================================

machine = stlread(machinePath);

machine_patch = patch('Faces',machine.ConnectivityList,...
      'Vertices',machine.Points,...
      'FaceColor',[0.65 0.67 0.70],...   % realistic steel color
      'EdgeColor','none',...
      'FaceLighting','gouraud',...
      'SpecularStrength',0.6,...
      'SpecularExponent',25,...
      'AmbientStrength',0.3,...
      'DiffuseStrength',0.8);

%% ==========================================================
% LOAD DRILL BIT
%% ==========================================================

drill = stlread(drillPath);

vertices = drill.Points;

drill_patch = patch('Faces',drill.ConnectivityList,...
                    'Vertices',vertices,...
                    'FaceColor',[0 1 0],...
                    'EdgeColor','none',...
                    'FaceLighting','gouraud');

%% ==========================================================
% TITLE
%% ==========================================================

title_handle = title("Waiting for Controller Output...","Color","y");

blink_counter = 0;

%% ==========================================================
% MAIN LOOP
%% ==========================================================

while isvalid(fig)

    %% WAIT FOR ML OUTPUT

    if ~isfile('prediction_output.csv')
        pause(0.5);
        continue;
    end

    try

        data = readtable('prediction_output.csv');

        wear   = data.Predicted_Wear(end);
        RUL    = data.RUL_Cycles(end);
        health = data.Health_Index(end);
        risk   = string(data.Risk_Level(end));
        state  = string(data.System_State(end));

    catch
        pause(0.5);
        continue;
    end

    %% ======================================================
    % SENSOR VALUES FROM DATASET
    %% ======================================================

    if row_index > height(dataset)
        row_index = 1;
    end

    JointTemp = dataset.temperature(row_index);
    Vibration = dataset.vibration(row_index);
    Torque    = dataset.torque(row_index);
    Speed     = dataset.rpm(row_index);

    %% ======================================================
    % DEBUG PRINT (CONFIRM DATASET MATCH)
    %% ======================================================

    disp("--------------------------------------------------")
    disp("Dataset Row : " + row_index)
    disp("Temperature : " + JointTemp)
    disp("Vibration   : " + Vibration)
    disp("Torque      : " + Torque)
    disp("RPM         : " + Speed)
    disp("Pred Wear   : " + wear)
    disp("RUL         : " + RUL)
    disp("Health      : " + health)
    disp("Risk        : " + risk)
    disp("--------------------------------------------------")

    row_index = row_index + 1;

   %% ======================================================
% TOOL COLOR BASED ON STATE (WITH BLINKING)
%% ======================================================

blink_counter = blink_counter + 1;

switch state

    case "NORMAL"
        set(drill_patch,'FaceColor',[0 1 0]);

    case "WARNING"
        set(drill_patch,'FaceColor',[1 1 0]);

    case "CRITICAL"

        % Blink between orange and red
        if mod(blink_counter,2)==0
            set(drill_patch,'FaceColor',[1 0.5 0]);
        else
            set(drill_patch,'FaceColor',[1 0 0]);
        end

    case "FAILURE"

        % Fast blinking red
        if mod(blink_counter,2)==0
            set(drill_patch,'FaceColor',[1 0 0]);
        else
            set(drill_patch,'FaceColor',[0.4 0 0]);
        end

end

    %% ======================================================
    % HEALTH BASED TITLE COLOR
    %% ======================================================

    if health > 70
        title_color = [0 1 0];
    elseif health > 40
        title_color = [1 0.6 0];
    else
        title_color = [1 0 0];
    end

    if isvalid(title_handle)

        title_handle.String = {
            "Industrial AI Hybrid Digital Twin"
            "----------------------------------------"
            "Tool Wear          : " + num2str(wear,"%.2f") + " %"
            "Remaining Life     : " + num2str(RUL,"%.0f") + " cycles"
            "Health Index       : " + num2str(health,"%.2f") + " %"
            "System State       : " + state
            "Risk Level         : " + risk
        };

        title_handle.Color = title_color;

    end

    %% ======================================================
    % EXPORT JSON FOR DASHBOARD
    %% ======================================================

    current_color = get(drill_patch,'FaceColor');

    drill_rgb = round(current_color*255);
    title_rgb = round(title_color*255);

    DrillColorHex = sprintf('#%02X%02X%02X',drill_rgb);
    TitleColorHex = sprintf('#%02X%02X%02X',title_rgb);

    visual_state = struct;

    visual_state.DatasetRow = row_index;   % <-- IMPORTANT ADDITION

    visual_state.Predicted_Wear = wear;
    visual_state.RUL_Cycles     = RUL;
    visual_state.Health_Index   = health;
    visual_state.Risk           = risk;
    visual_state.System_State   = state;

    visual_state.JointTemp = JointTemp;
    visual_state.Vibration = Vibration;
    visual_state.Torque    = Torque;
    visual_state.Speed     = Speed;

    visual_state.DrillColorHex = DrillColorHex;
    visual_state.TitleColorHex = TitleColorHex;

    json_text = jsonencode(visual_state);

    fid = fopen('visual_state.json','w');

    if fid ~= -1
        fprintf(fid,'%s',json_text);
        fclose(fid);
    end

    drawnow;
    pause(0.2)

end

disp("Digital Twin stopped safely.");