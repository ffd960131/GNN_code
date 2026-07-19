% Corrected observation-aware graph neural tomography script for Jinan data.
%
% Required files:
%   node_jinan.csv
%   edge_jinan.csv
%   traj_jinan.csv


clear; clc; close all;

%% ===================== USER-CONTROLLABLE SETTINGS =====================

nodeFile = "node_jinan.csv";
edgeFile = "edge_jinan.csv";
trajFile = "traj_jinan.csv";

FIG_FONT_NAME = "Times New Roman";
FIG_FONT_SIZE = 16;

SAVE_FIGURES = true;
outputFolder = "jinan_gnn_figures_corrected_v8";

DT_SECONDS = 300;
DAY_SECONDS = 24 * 3600;
NUM_TIME_BINS = ceil(DAY_SECONDS / DT_SECONDS);

MAX_TRAJ_TO_USE = inf;
READ_SIZE = 50000;

SPEED_MIN_KMH = 3;
SPEED_MAX_KMH = 120;

MIN_DIRECT_TRANSITIONS_FOR_SUPERVISION = 1;

NUM_EPOCHS = 400;

LEARNING_RATE = 0.030;
ADAM_BETA1 = 0.9;
ADAM_BETA2 = 0.999;
ADAM_EPS = 1e-8;

TRAIN_RATIO = 0.70;
VAL_RATIO = 0.15;

LAMBDA_PHYS = 5e-5;
L2_REG = 1e-5;
MINI_BATCH_SIZE = 1024;
HIDDEN_DIM = 32;
DROPOUT_RATE = 0.15;
INPUT_NOISE_STD = 0.01;
INIT_WEIGHT_SCALE = 0.05;
PHYS_BATCH_RATIO = 0.25;


RANDOM_SEED = 42;
rng(RANDOM_SEED);

if SAVE_FIGURES && ~exist(outputFolder, "dir")
    mkdir(outputFolder);
end

fprintf("\n=== Corrected observation-aware GNN analysis for Jinan ===\n");

%% ===================== 1. READ NODE AND EDGE FILES =====================

fprintf("Reading node file...\n");

nodeOpts = detectImportOptions(nodeFile, "Delimiter", ",");
nodeOpts.VariableNamingRule = "preserve";
nodeTbl = readtable(nodeFile, nodeOpts);

NodeID = round(nodeTbl.("NodeID"));
nodeLon = nodeTbl.("Longitude");
nodeLat = nodeTbl.("Latitude");
hasCamera = logical(nodeTbl.("HasCamera"));

N = height(nodeTbl);
numCameraNodes = nnz(hasCamera);

maxNodeID = max(NodeID);
nodeIndexByID = zeros(maxNodeID + 1, 1);
nodeIndexByID(NodeID + 1) = (1:N)';

fprintf("Nodes: %d; camera nodes: %d\n", N, numCameraNodes);

fprintf("Reading edge file...\n");

edgeOpts = detectImportOptions(edgeFile, "Delimiter", ",");
edgeOpts.VariableNamingRule = "preserve";
edgeOpts = setvartype(edgeOpts, "Class", "string");
edgeOpts = setvartype(edgeOpts, "Geometry", "string");
edgeTbl = readtable(edgeFile, edgeOpts);

originID = round(edgeTbl.("Origin"));
destID = round(edgeTbl.("Destination"));
edgeClassRaw = lower(strtrim(string(edgeTbl.("Class"))));
edgeClassRaw(edgeClassRaw == "") = "unknown";
edgeGeom = string(edgeTbl.("Geometry"));
edgeLengthM = edgeTbl.("Length");

E = height(edgeTbl);

validOrigin = originID >= 0 & originID <= maxNodeID;
validDest = destID >= 0 & destID <= maxNodeID;

originNodeIdx = zeros(E, 1);
destNodeIdx = zeros(E, 1);

originNodeIdx(validOrigin) = nodeIndexByID(originID(validOrigin) + 1);
destNodeIdx(validDest) = nodeIndexByID(destID(validDest) + 1);

validEdge = originNodeIdx > 0 & destNodeIdx > 0;

fprintf("Edges: %d; valid endpoint edges: %d\n", E, nnz(validEdge));

pairKey = originID * double(maxNodeID + 1) + destID;
if numel(unique(pairKey)) < E
    warning("Duplicate Origin-Destination pairs detected. Current lookup keeps summed sparse entries.");
end

pairToEdge = sparse(originID(validEdge) + 1, ...
                    destID(validEdge) + 1, ...
                    find(validEdge), ...
                    maxNodeID + 1, ...
                    maxNodeID + 1);

edgeOriginLon = nodeLon(originNodeIdx);
edgeOriginLat = nodeLat(originNodeIdx);
edgeDestLon = nodeLon(destNodeIdx);
edgeDestLat = nodeLat(destNodeIdx);

edgeMidLon = 0.5 * (edgeOriginLon + edgeDestLon);
edgeMidLat = 0.5 * (edgeOriginLat + edgeDestLat);

edgeOriginCamera = double(hasCamera(originNodeIdx));
edgeDestCamera = double(hasCamera(destNodeIdx));
edgeCameraExposure = 0.5 * (edgeOriginCamera + edgeDestCamera);

[classNames, ~, classID] = unique(edgeClassRaw);
numClasses = numel(classNames);
classOneHot = full(sparse(1:E, classID, 1, E, numClasses));

fprintf("Road classes: %d\n", numClasses);

%% ===================== 2. GEOMETRY FEATURES ============================

fprintf("Computing edge geometry descriptors...\n");

edgeSinuosity = ones(E, 1);
edgeCurvature = zeros(E, 1);
edgeBearing = zeros(E, 1);

for e = 1:E
    [edgeSinuosity(e), edgeCurvature(e), edgeBearing(e)] = ...
        computeGeometryMetrics(edgeGeom(e));
end

edgeSinuosity(~isfinite(edgeSinuosity)) = 1;
edgeCurvature(~isfinite(edgeCurvature)) = 0;
edgeBearing(~isfinite(edgeBearing)) = 0;

%% ===================== 3. GRAPH MATRICES ===============================

fprintf("Constructing graph and line-graph matrices...\n");

IncOrig = sparse(originNodeIdx(validEdge), find(validEdge), 1, N, E);
IncDest = sparse(destNodeIdx(validEdge), find(validEdge), 1, N, E);

A_down = spones(IncDest' * IncOrig);
A_up = A_down';

A_line = spones(A_down + A_up);
A_line = A_line - spdiags(diag(A_line), 0, E, E);
A_line = spones(A_line);

lineDegree = full(sum(A_line, 2));
A_row = spdiags(1 ./ max(lineDegree, 1), 0, E, E) * A_line;

M_cons = IncDest - IncOrig;

nodeInDegree = full(sum(IncDest, 2));
nodeOutDegree = full(sum(IncOrig, 2));
nodeTotalDegree = nodeInDegree + nodeOutDegree;

edgeOriginOutDegree = nodeOutDegree(originNodeIdx);
edgeDestInDegree = nodeInDegree(destNodeIdx);

fprintf("Line-graph nonzeros: %d\n", nnz(A_line));

%% ===================== 4. PROCESS TRAJECTORY FILE ======================

fprintf("Counting trajectory lines...\n");

numTrajInFile = countTextLines(trajFile) - 1;
numTrajToAllocate = min(numTrajInFile, MAX_TRAJ_TO_USE);

if isinf(numTrajToAllocate)
    numTrajToAllocate = numTrajInFile;
end

numTrajToAllocate = double(numTrajToAllocate);

fprintf("Trajectories in file: %d; trajectories to use: %d\n", ...
    numTrajInFile, numTrajToAllocate);

depSec = nan(numTrajToAllocate, 1);
durSec = nan(numTrajToAllocate, 1);
trajLengthM = nan(numTrajToAllocate, 1);
trajAvgSpeedKmh = nan(numTrajToAllocate, 1);
trajNumPoints = nan(numTrajToAllocate, 1);
trajCameraTouchRatio = nan(numTrajToAllocate, 1);

edgeDirectCount = zeros(E, 1);
edgeTravelTimeSum = zeros(E, 1);
edgeTravelTimeCount = zeros(E, 1);
edgeTimeCount = zeros(E, NUM_TIME_BINS);

nodeCameraTimeCount = zeros(N, NUM_TIME_BINS);

totalTransitions = 0;
matchedTransitions = 0;
unmatchedTransitions = 0;

ds = tabularTextDatastore(trajFile, "Delimiter", ",", "ReadSize", READ_SIZE);
ds.SelectedVariableNames = ["Points", "DepartureTime", "Duration", "Length"];

processedTraj = 0;
chunkID = 0;

while hasdata(ds)
    chunkID = chunkID + 1;

    if processedTraj >= MAX_TRAJ_TO_USE
        break;
    end

    Tchunk = read(ds);

    remaining = MAX_TRAJ_TO_USE - processedTraj;
    if isinf(remaining)
        takeN = height(Tchunk);
    else
        takeN = min(height(Tchunk), remaining);
    end

    Tchunk = Tchunk(1:takeN, :);

    chunkEdgeIdxCell = cell(takeN, 1);
    chunkEdgeBinCell = cell(takeN, 1);
    chunkEdgeTtCell = cell(takeN, 1);

    chunkCamNodeCell = cell(takeN, 1);
    chunkCamBinCell = cell(takeN, 1);

    for r = 1:takeN
        globalRow = processedTraj + r;

        dep = Tchunk.("DepartureTime")(r);
        dur = Tchunk.("Duration")(r);
        lenM = Tchunk.("Length")(r);

        depSec(globalRow) = dep;
        durSec(globalRow) = dur;
        trajLengthM(globalRow) = lenM;

        if dur > 0
            trajAvgSpeedKmh(globalRow) = (lenM / 1000) / (dur / 3600);
        end

        pointString = Tchunk.("Points")(r);
        [trajNodeIDs, trajTimes] = parseTrajectoryPoints(pointString);

        K = numel(trajNodeIDs);
        trajNumPoints(globalRow) = K;

        if K == 0
            continue;
        end

        knownNodeMask = trajNodeIDs >= 0 & trajNodeIDs <= maxNodeID;
        knownNodeIDs = round(trajNodeIDs(knownNodeMask));
        knownTimes = trajTimes(knownNodeMask);

        knownNodeIdx = nodeIndexByID(knownNodeIDs + 1);
        validKnown = knownNodeIdx > 0 & isfinite(knownTimes);

        knownNodeIdx = knownNodeIdx(validKnown);
        knownTimes = knownTimes(validKnown);

        if ~isempty(knownNodeIdx)
            trajCameraTouchRatio(globalRow) = mean(hasCamera(knownNodeIdx));
        end

        if ~isempty(knownNodeIdx)
            camMaskLocal = hasCamera(knownNodeIdx);
            camNodes = knownNodeIdx(camMaskLocal);
            camTimes = knownTimes(camMaskLocal);

            camBins = floor(camTimes / DT_SECONDS) + 1;
            validCamTime = camBins >= 1 & camBins <= NUM_TIME_BINS;

            chunkCamNodeCell{r} = camNodes(validCamTime);
            chunkCamBinCell{r} = camBins(validCamTime);
        end

        if K >= 2
            o = round(trajNodeIDs(1:end-1));
            d = round(trajNodeIDs(2:end));
            t0 = trajTimes(1:end-1);
            t1 = trajTimes(2:end);

            totalTransitions = totalTransitions + numel(o);

            validPair = o >= 0 & o <= maxNodeID & ...
                        d >= 0 & d <= maxNodeID & ...
                        isfinite(t0) & isfinite(t1);

            oValid = o(validPair);
            dValid = d(validPair);
            t0Valid = t0(validPair);
            t1Valid = t1(validPair);

            if ~isempty(oValid)
                linPair = sub2ind(size(pairToEdge), oValid + 1, dValid + 1);
                eIdx = full(pairToEdge(linPair));

                positiveMatch = eIdx > 0;

                matchedTransitions = matchedTransitions + nnz(positiveMatch);
                unmatchedTransitions = unmatchedTransitions + numel(o) - nnz(positiveMatch);

                if any(positiveMatch)
                    matchedEdges = eIdx(positiveMatch);
                    matchedT0 = t0Valid(positiveMatch);
                    matchedT1 = t1Valid(positiveMatch);
                    transitionTT = matchedT1 - matchedT0;

                    validTT = transitionTT > 0 & isfinite(transitionTT);
                    matchedEdges = matchedEdges(validTT);
                    matchedT0 = matchedT0(validTT);
                    transitionTT = transitionTT(validTT);

                    bins = floor(matchedT0 / DT_SECONDS) + 1;
                    validBins = bins >= 1 & bins <= NUM_TIME_BINS;

                    chunkEdgeIdxCell{r} = matchedEdges(validBins);
                    chunkEdgeBinCell{r} = bins(validBins);
                    chunkEdgeTtCell{r} = transitionTT(validBins);
                end
            else
                unmatchedTransitions = unmatchedTransitions + numel(o);
            end
        end
    end

    chunkEdgeIdx = vertcat(chunkEdgeIdxCell{:});
    chunkEdgeBin = vertcat(chunkEdgeBinCell{:});
    chunkEdgeTt = vertcat(chunkEdgeTtCell{:});

    if ~isempty(chunkEdgeIdx)
        edgeDirectCount = edgeDirectCount + accumarray(chunkEdgeIdx, 1, [E, 1], @sum, 0);
        edgeTravelTimeSum = edgeTravelTimeSum + accumarray(chunkEdgeIdx, chunkEdgeTt, [E, 1], @sum, 0);
        edgeTravelTimeCount = edgeTravelTimeCount + accumarray(chunkEdgeIdx, 1, [E, 1], @sum, 0);
        edgeTimeCount = edgeTimeCount + accumarray([chunkEdgeIdx, chunkEdgeBin], 1, [E, NUM_TIME_BINS], @sum, 0);
    end

    chunkCamNode = vertcat(chunkCamNodeCell{:});
    chunkCamBin = vertcat(chunkCamBinCell{:});

    if ~isempty(chunkCamNode)
        nodeCameraTimeCount = nodeCameraTimeCount + ...
            accumarray([chunkCamNode, chunkCamBin], 1, [N, NUM_TIME_BINS], @sum, 0);
    end

    processedTraj = processedTraj + takeN;

    if mod(chunkID, 5) == 0 || processedTraj >= numTrajToAllocate
        fprintf("Processed %d trajectories...\n", processedTraj);
    end
end

depSec = depSec(1:processedTraj);
durSec = durSec(1:processedTraj);
trajLengthM = trajLengthM(1:processedTraj);
trajAvgSpeedKmh = trajAvgSpeedKmh(1:processedTraj);
trajNumPoints = trajNumPoints(1:processedTraj);
trajCameraTouchRatio = trajCameraTouchRatio(1:processedTraj);

fprintf("Trajectory processing complete.\n");
fprintf("Total consecutive transitions: %d\n", totalTransitions);
fprintf("Matched direct edge transitions: %d\n", matchedTransitions);
fprintf("Unmatched transitions: %d\n", unmatchedTransitions);

%% ===================== 5. LINK STATE ESTIMATION ========================

fprintf("Estimating link-level physical states...\n");

qMeanVehPerHour = mean(edgeTimeCount, 2) * (3600 / DT_SECONDS);
qTimeVehPerHour = edgeTimeCount * (3600 / DT_SECONDS);

meanEdgeTT = edgeTravelTimeSum ./ max(edgeTravelTimeCount, 1);

speedObsKmh = nan(E, 1);
validTT = edgeTravelTimeCount > 0 & meanEdgeTT > 0;

speedObsKmh(validTT) = ...
    (edgeLengthM(validTT) / 1000) ./ (meanEdgeTT(validTT) / 3600);

validSpeed = isfinite(speedObsKmh) & ...
             speedObsKmh >= SPEED_MIN_KMH & ...
             speedObsKmh <= SPEED_MAX_KMH;

if any(validSpeed)
    globalMedianSpeed = median(speedObsKmh(validSpeed));
else
    globalMedianSpeed = 35;
end

speedEstKmh = speedObsKmh;

for c = 1:numClasses
    idxCValid = classID == c & validSpeed;
    if any(idxCValid)
        medC = median(speedObsKmh(idxCValid));
    else
        medC = globalMedianSpeed;
    end

    idxCFill = classID == c & ~validSpeed;
    speedEstKmh(idxCFill) = medC;
end

speedEstKmh = min(max(speedEstKmh, SPEED_MIN_KMH), SPEED_MAX_KMH);

densityVehPerKm = qMeanVehPerHour ./ max(speedEstKmh, eps);
travelTimeSec = (edgeLengthM / 1000) ./ max(speedEstKmh, eps) * 3600;

nodeConservationResidual = M_cons * qMeanVehPerHour;
absNodeResidual = abs(nodeConservationResidual);

nodeCameraRateVehPerHour = mean(nodeCameraTimeCount, 2) * (3600 / DT_SECONDS);

%% ===================== 6. CORRECTED TRAIN / VAL / TEST SPLIT ===========

fprintf("Preparing leakage-free training data...\n");

observedEdges = find(edgeDirectCount >= MIN_DIRECT_TRANSITIONS_FOR_SUPERVISION & ...
                     qMeanVehPerHour > 0 & ...
                     isfinite(qMeanVehPerHour));

if numel(observedEdges) < 100
    warning("Few observed edges are available for training. Consider lowering MIN_DIRECT_TRANSITIONS_FOR_SUPERVISION.");
end

[trainEdges, valEdges, testEdges] = stratifiedEdgeSplit( ...
    observedEdges, ...
    qMeanVehPerHour, ...
    edgeCameraExposure, ...
    TRAIN_RATIO, ...
    VAL_RATIO, ...
    RANDOM_SEED);

fprintf("Observed supervised edges: %d\n", numel(observedEdges));
fprintf("Train edges: %d; validation edges: %d; test edges: %d\n", ...
    numel(trainEdges), numel(valEdges), numel(testEdges));

q95 = localPercentile(qMeanVehPerHour(observedEdges), 95);

if ~isfinite(q95) || q95 <= 0
    q95 = max(qMeanVehPerHour(observedEdges));
end

if ~isfinite(q95) || q95 <= 0
    q95 = 1;
end

flowLogScale = log1p(q95);

targetY = log1p(qMeanVehPerHour) / flowLogScale;
targetY(~isfinite(targetY)) = 0;

qScalePhys = q95;

%% ===================== 7. LEAKAGE-FREE GRAPH FEATURES ==================

fprintf("Constructing leakage-free graph features...\n");

qKnownTrain = zeros(E, 1);
qKnownTrain(trainEdges) = qMeanVehPerHour(trainEdges);

qKnownTrainNorm = log1p(qKnownTrain) / flowLogScale;

qNeighborDown = A_down;
degDown = full(sum(qNeighborDown, 2));
A_down_row = spdiags(1 ./ max(degDown, 1), 0, E, E) * qNeighborDown;

qNeighborUp = A_up;
degUp = full(sum(qNeighborUp, 2));
A_up_row = spdiags(1 ./ max(degUp, 1), 0, E, E) * qNeighborUp;

neighborFlowAll = A_row * qKnownTrainNorm;
neighborFlowDown = A_down_row * qKnownTrainNorm;
neighborFlowUp = A_up_row * qKnownTrainNorm;

neighborObsAll = A_row * double(qKnownTrain > 0);
neighborObsDown = A_down_row * double(qKnownTrain > 0);
neighborObsUp = A_up_row * double(qKnownTrain > 0);

originCamRate = nodeCameraRateVehPerHour(originNodeIdx) / max(qScalePhys, 1);
destCamRate = nodeCameraRateVehPerHour(destNodeIdx) / max(qScalePhys, 1);

edgeLengthLog = log1p(edgeLengthM);
edgeLengthLog(~isfinite(edgeLengthLog)) = 0;

continuousFeatures = [ ...
    edgeLengthLog, ...
    edgeSinuosity, ...
    edgeCurvature, ...
    sin(edgeBearing), ...
    cos(edgeBearing), ...
    edgeCameraExposure, ...
    originCamRate, ...
    destCamRate, ...
    neighborFlowAll, ...
    neighborFlowDown, ...
    neighborFlowUp, ...
    neighborObsAll, ...
    neighborObsDown, ...
    neighborObsUp, ...
    log1p(edgeOriginOutDegree), ...
    log1p(edgeDestInDegree) ...
];

continuousFeatures(~isfinite(continuousFeatures)) = 0;

muFeat = mean(continuousFeatures(trainEdges, :), 1);
sdFeat = std(continuousFeatures(trainEdges, :), 0, 1);
sdFeat(sdFeat < 1e-12) = 1;

continuousFeaturesZ = (continuousFeatures - muFeat) ./ sdFeat;
continuousFeaturesZ(~isfinite(continuousFeaturesZ)) = 0;

X = [ones(E, 1), continuousFeaturesZ, classOneHot];
P = size(X, 2);

contFeatureNames = [ ...
    "log_length", ...
    "sinuosity", ...
    "curvature", ...
    "sin_bearing", ...
    "cos_bearing", ...
    "camera_exposure", ...
    "origin_camera_rate", ...
    "dest_camera_rate", ...
    "neighbor_flow_all", ...
    "neighbor_flow_down", ...
    "neighbor_flow_up", ...
    "neighbor_obs_all", ...
    "neighbor_obs_down", ...
    "neighbor_obs_up", ...
    "origin_out_degree", ...
    "dest_in_degree" ...
];

featureNames = ["Intercept", contFeatureNames, "class:" + classNames(:)'];

%% ===================== 8. TRAIN CORRECTED GRAPH DECODER ================

fprintf("Training corrected leakage-free mini-batch graph decoder...\n");

% -------------------------------------------------------------------------
% Implemented decoder:
%   X -> hidden layer -> dropout -> output layer -> softplus -> inverse log scale
% -------------------------------------------------------------------------

trainEdges = trainEdges(:);
valEdges = valEdges(:);
testEdges = testEdges(:);

numTrainEdges = numel(trainEdges);
numMiniBatches = max(1, ceil(numTrainEdges / MINI_BATCH_SIZE));

% Randomly initialized hidden layer.
W1 = INIT_WEIGHT_SCALE * randn(P, HIDDEN_DIM);
b1 = zeros(1, HIDDEN_DIM);

W2 = INIT_WEIGHT_SCALE * randn(HIDDEN_DIM, 1);
meanTrainTarget = mean(targetY(trainEdges));
b2 = inverseSoftplus(max(meanTrainTarget, 1e-4));

% Adam states.
mW1 = zeros(size(W1));
vW1 = zeros(size(W1));
mb1 = zeros(size(b1));
vb1 = zeros(size(b1));

mW2 = zeros(size(W2));
vW2 = zeros(size(W2));
mb2 = 0;
vb2 = 0;

adamStep = 0;

lossTotalRaw = nan(NUM_EPOCHS, 1);
lossTrainRaw = nan(NUM_EPOCHS, 1);
lossValRaw = nan(NUM_EPOCHS, 1);
lossTestRaw = nan(NUM_EPOCHS, 1);
lossPhysRaw = nan(NUM_EPOCHS, 1);
learningRateRaw = nan(NUM_EPOCHS, 1);
paramNormRaw = nan(NUM_EPOCHS, 1);
gradNormRaw = nan(NUM_EPOCHS, 1);

rmseTrainRaw = nan(NUM_EPOCHS, 1);
rmseValRaw = nan(NUM_EPOCHS, 1);
rmseTestRaw = nan(NUM_EPOCHS, 1);

nodeConsWeight = 1 ./ sqrt(max(nodeTotalDegree, 1));

for epoch = 1:NUM_EPOCHS
    lr = LEARNING_RATE * 0.5 * (1 + cos(pi * (epoch - 1) / NUM_EPOCHS));

    shuffledTrainEdges = trainEdges(randperm(numTrainEdges));

    epochTrainLossSum = 0;
    epochPhysLossSum = 0;
    epochTotalLossSum = 0;
    epochGradNormSum = 0;

    for mb = 1:numMiniBatches
        batchStart = (mb - 1) * MINI_BATCH_SIZE + 1;
        batchEnd = min(mb * MINI_BATCH_SIZE, numTrainEdges);
        batchEdges = shuffledTrainEdges(batchStart:batchEnd);
        batchSize = numel(batchEdges);

        % Mini-batch input with small random perturbation.
        Xb = X(batchEdges, :);
        if INPUT_NOISE_STD > 0
            noiseMask = ones(size(Xb));
            noiseMask(:, 1) = 0; % do not perturb intercept
            Xb = Xb + INPUT_NOISE_STD * randn(size(Xb)) .* noiseMask;
        end

        yb = targetY(batchEdges);

        % -------------------------- Forward pass --------------------------
        Z1 = Xb * W1 + b1;
        H1 = reluStable(Z1);

        if DROPOUT_RATE > 0
            dropoutMask = double(rand(size(H1)) > DROPOUT_RATE) / max(1 - DROPOUT_RATE, eps);
            H1Drop = H1 .* dropoutMask;
        else
            dropoutMask = ones(size(H1));
            H1Drop = H1;
        end

        zBatch = H1Drop * W2 + b2;
        yHatBatch = softplusStable(zBatch);
        dy_dzBatch = sigmoidStable(zBatch);

        batchResidual = yHatBatch - yb;
        trainLossBatch = mean(batchResidual .^ 2);

        % ----------------------- Physics regularization -------------------

        [yHatAllTrainMode, cacheAllTrainMode] = decoderForward( ...
            X, W1, b1, W2, b2, 0, false);

        expoArg = min(yHatAllTrainMode * flowLogScale, 30);
        qHatVehPerHour = expm1(expoArg);
        dq_dy = flowLogScale * exp(expoArg);

        consResidual = nodeConsWeight .* ((M_cons * qHatVehPerHour) / qScalePhys);
        physLoss = mean(consResidual .^ 2);

        totalLossBatch = trainLossBatch + ...
                         LAMBDA_PHYS * physLoss + ...
                         L2_REG * (sum(W1(:) .^ 2) + sum(W2(:) .^ 2) + sum(b1(:) .^ 2) + b2 .^ 2);

        % ------------------------- Backpropagation ------------------------
        gradYBatch = zeros(batchSize, 1);
        gradYBatch(:) = (2 / batchSize) * batchResidual;

        gradZBatch = gradYBatch .* dy_dzBatch;

        gradW2 = H1Drop' * gradZBatch;
        gradb2 = sum(gradZBatch);

        gradH1Drop = gradZBatch * W2';
        gradH1 = gradH1Drop .* dropoutMask;
        gradZ1 = gradH1 .* double(Z1 > 0);

        gradW1 = Xb' * gradZ1;
        gradb1 = sum(gradZ1, 1);

        % Physics gradient through full-graph decoder.
        gradPhysQ = (2 / N) * ...
            (M_cons' * (nodeConsWeight .^ 2 .* ((M_cons * qHatVehPerHour) / qScalePhys))) ...
            / qScalePhys;

        gradPhysY = gradPhysQ .* dq_dy;
        gradPhysZ = gradPhysY .* cacheAllTrainMode.dy_dz;

        gradPhysW2 = cacheAllTrainMode.H1' * gradPhysZ;
        gradPhysb2 = sum(gradPhysZ);

        gradPhysH1 = gradPhysZ * W2';
        gradPhysZ1 = gradPhysH1 .* double(cacheAllTrainMode.Z1 > 0);

        gradPhysW1 = X' * gradPhysZ1;
        gradPhysb1 = sum(gradPhysZ1, 1);

        gradW1 = gradW1 + LAMBDA_PHYS * gradPhysW1 + 2 * L2_REG * W1;
        gradb1 = gradb1 + LAMBDA_PHYS * gradPhysb1 + 2 * L2_REG * b1;
        gradW2 = gradW2 + LAMBDA_PHYS * gradPhysW2 + 2 * L2_REG * W2;
        gradb2 = gradb2 + LAMBDA_PHYS * gradPhysb2 + 2 * L2_REG * b2;

        gradNorm = sqrt( ...
            sum(gradW1(:) .^ 2) + ...
            sum(gradb1(:) .^ 2) + ...
            sum(gradW2(:) .^ 2) + ...
            gradb2 .^ 2);

        % --------------------------- Adam update --------------------------
        adamStep = adamStep + 1;

        [W1, mW1, vW1] = adamUpdate(W1, gradW1, mW1, vW1, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);
        [b1, mb1, vb1] = adamUpdate(b1, gradb1, mb1, vb1, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);
        [W2, mW2, vW2] = adamUpdate(W2, gradW2, mW2, vW2, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);
        [b2, mb2, vb2] = adamUpdate(b2, gradb2, mb2, vb2, adamStep, lr, ADAM_BETA1, ADAM_BETA2, ADAM_EPS);

        epochTrainLossSum = epochTrainLossSum + trainLossBatch * batchSize;
        epochPhysLossSum = epochPhysLossSum + physLoss;
        epochTotalLossSum = epochTotalLossSum + totalLossBatch;
        epochGradNormSum = epochGradNormSum + gradNorm;
    end

    % -------------------------- Epoch evaluation --------------------------
    [yHatAll, ~] = decoderForward(X, W1, b1, W2, b2, 0, false);

    trainResidual = yHatAll(trainEdges) - targetY(trainEdges);
    valResidual = yHatAll(valEdges) - targetY(valEdges);
    testResidualY = yHatAll(testEdges) - targetY(testEdges);

    trainLoss = mean(trainResidual .^ 2);
    valLoss = mean(valResidual .^ 2);
    testLoss = mean(testResidualY .^ 2);

    expoArgEval = min(yHatAll * flowLogScale, 30);
    qHatVehPerHourEval = expm1(expoArgEval);

    consResidualEval = nodeConsWeight .* ((M_cons * qHatVehPerHourEval) / qScalePhys);
    physLossEval = mean(consResidualEval .^ 2);

    totalLossEval = trainLoss + ...
                    LAMBDA_PHYS * physLossEval + ...
                    L2_REG * (sum(W1(:) .^ 2) + sum(W2(:) .^ 2) + sum(b1(:) .^ 2) + b2 .^ 2);

    lossTotalRaw(epoch) = totalLossEval;
    lossTrainRaw(epoch) = trainLoss;
    lossValRaw(epoch) = valLoss;
    lossTestRaw(epoch) = testLoss;
    lossPhysRaw(epoch) = physLossEval;
    learningRateRaw(epoch) = lr;
    paramNormRaw(epoch) = sqrt(sum(W1(:) .^ 2) + sum(W2(:) .^ 2) + sum(b1(:) .^ 2) + b2 .^ 2);
    gradNormRaw(epoch) = epochGradNormSum / numMiniBatches;

    rmseTrainRaw(epoch) = sqrt(mean((qHatVehPerHourEval(trainEdges) - qMeanVehPerHour(trainEdges)) .^ 2));
    rmseValRaw(epoch) = sqrt(mean((qHatVehPerHourEval(valEdges) - qMeanVehPerHour(valEdges)) .^ 2));
    rmseTestRaw(epoch) = sqrt(mean((qHatVehPerHourEval(testEdges) - qMeanVehPerHour(testEdges)) .^ 2));
end

[yPred, ~] = decoderForward(X, W1, b1, W2, b2, 0, false);
qPredVehPerHour = expm1(min(yPred * flowLogScale, 30));

trainRMSE = sqrt(mean((qPredVehPerHour(trainEdges) - qMeanVehPerHour(trainEdges)) .^ 2));
valRMSE = sqrt(mean((qPredVehPerHour(valEdges) - qMeanVehPerHour(valEdges)) .^ 2));
testRMSE = sqrt(mean((qPredVehPerHour(testEdges) - qMeanVehPerHour(testEdges)) .^ 2));

trainMAE = mean(abs(qPredVehPerHour(trainEdges) - qMeanVehPerHour(trainEdges)));
valMAE = mean(abs(qPredVehPerHour(valEdges) - qMeanVehPerHour(valEdges)));
testMAE = mean(abs(qPredVehPerHour(testEdges) - qMeanVehPerHour(testEdges)));

fprintf("Training complete.\n");
fprintf("Final raw train loss: %.6g\n", lossTrainRaw(end));
fprintf("Final raw validation loss: %.6g\n", lossValRaw(end));
fprintf("Final raw test loss: %.6g\n", lossTestRaw(end));
fprintf("Train RMSE: %.4f veh/h; validation RMSE: %.4f veh/h; test RMSE: %.4f veh/h\n", ...
    trainRMSE, valRMSE, testRMSE);
fprintf("Train MAE: %.4f veh/h; validation MAE: %.4f veh/h; test MAE: %.4f veh/h\n", ...
    trainMAE, valMAE, testMAE);
%% ===================== 9. DERIVED DIAGNOSTICS ==========================

fprintf("Computing observability and diagnostic scores...\n");

cameraNodeIdx = find(hasCamera);

nearestCameraDistNodeKm = nearestPointDistanceKmBlock( ...
    nodeLon, nodeLat, nodeLon(cameraNodeIdx), nodeLat(cameraNodeIdx), 1000);

nearestCameraDistEdgeKm = nearestPointDistanceKmBlock( ...
    edgeMidLon, edgeMidLat, nodeLon(cameraNodeIdx), nodeLat(cameraNodeIdx), 1000);

edgeInformationScore = log1p(qPredVehPerHour) .* ...
                       (1 + edgeCameraExposure) ./ ...
                       (1 + nearestCameraDistEdgeKm);

edgeInformationScore = normalize01(edgeInformationScore);

nodeIncidentPredFlow = full((abs(M_cons) > 0) * qPredVehPerHour);

nodeMarginalCameraValue = normalize01(nodeIncidentPredFlow) .* ...
                          (1 - double(hasCamera)) .* ...
                          (1 + normalize01(absNodeResidual)) .* ...
                          (1 + normalize01(nearestCameraDistNodeKm));

nodeCameraVulnerability = normalize01(nodeIncidentPredFlow + nodeCameraRateVehPerHour) .* ...
                          double(hasCamera);

nodeMarginalCameraValue(~isfinite(nodeMarginalCameraValue)) = 0;
nodeCameraVulnerability(~isfinite(nodeCameraVulnerability)) = 0;

neighborPredFlow = A_row * qPredVehPerHour;
localFlowDisagreement = abs(qPredVehPerHour - neighborPredFlow);
localFlowDisagreement(lineDegree == 0) = 0;

predictionResidualAll = qPredVehPerHour - qMeanVehPerHour;
absPredictionResidualAll = abs(predictionResidualAll);

timeAxisHours = ((1:NUM_TIME_BINS) - 0.5) * DT_SECONDS / 3600;

depValid = isfinite(depSec) & depSec >= 0 & depSec < DAY_SECONDS;
depBins = floor(depSec(depValid) / DT_SECONDS) + 1;
depCounts = accumarray(depBins, 1, [NUM_TIME_BINS, 1], @sum, 0);
depCumulative = cumsum(depCounts) / max(sum(depCounts), 1);

meanSpeedByTime = fixedBinMean(depSec, trajAvgSpeedKmh, NUM_TIME_BINS, 0, DAY_SECONDS);
meanTouchByTime = fixedBinMean(depSec, trajCameraTouchRatio, NUM_TIME_BINS, 0, DAY_SECONDS);
meanLengthByTime = fixedBinMean(depSec, trajLengthM / 1000, NUM_TIME_BINS, 0, DAY_SECONDS);
meanPointsByTime = fixedBinMean(depSec, trajNumPoints, NUM_TIME_BINS, 0, DAY_SECONDS);

directTransitionsByBin = sum(edgeTimeCount, 1)';
cameraObsByBin = sum(nodeCameraTimeCount, 1)';
cameraCumulative = cumsum(cameraObsByBin) / max(sum(cameraObsByBin), 1);

activeEdgesByTime = sum(edgeTimeCount > 0, 1)';
activeEdgeShareByTime = activeEdgesByTime / E;
networkFlowByTime = sum(qTimeVehPerHour, 1)';
meanActiveFlowByTime = networkFlowByTime ./ max(activeEdgesByTime, 1);

flowHHIByTime = zeros(NUM_TIME_BINS, 1);
for k = 1:NUM_TIME_BINS
    qk = qTimeVehPerHour(:, k);
    sk = sum(qk);
    if sk > 0
        pk = qk / sk;
        flowHHIByTime(k) = sum(pk .^ 2);
    else
        flowHHIByTime(k) = NaN;
    end
end

nodeInPredFlow = full(IncDest * qPredVehPerHour);
nodeOutPredFlow = full(IncOrig * qPredVehPerHour);
nodeThroughputPred = nodeInPredFlow + nodeOutPredFlow;

maxLagBins = 24;
[autoLag, flowAutocorr] = localAutocorr(networkFlowByTime, maxLagBins);
[~, activeShareAutocorr] = localAutocorr(activeEdgeShareByTime, maxLagBins);
[xcorrLag, cameraEdgeXcorr] = localCrossCorr(directTransitionsByBin, cameraObsByBin, maxLagBins);

featureCorr = localCorrMatrix(continuousFeaturesZ(observedEdges, :));
featureLeverage = sqrt(sum(continuousFeaturesZ .^ 2, 2));

directSupportNorm = normalize01(log1p(edgeDirectCount));
neighborSupportNorm = normalize01(neighborObsAll);
distanceSupportNorm = normalize01(1 ./ (1 + nearestCameraDistEdgeKm));
reconstructionConfidence = normalize01( ...
    0.35 * directSupportNorm + ...
    0.25 * neighborSupportNorm + ...
    0.25 * edgeCameraExposure + ...
    0.15 * distanceSupportNorm);

uncertaintyProxy = normalize01( ...
    0.40 * (1 - reconstructionConfidence) + ...
    0.30 * normalize01(featureLeverage) + ...
    0.30 * normalize01(localFlowDisagreement));

edgePeakFlow = max(qTimeVehPerHour, [], 2);
[~, edgePeakBin] = max(qTimeVehPerHour, [], 2);
edgePeakHour = (edgePeakBin - 0.5) * DT_SECONDS / 3600;
edgePeakHour(edgePeakFlow <= 0) = NaN;

edgeTemporalEntropy = nan(E, 1);
edgeTemporalCV = nan(E, 1);
edgeTemporalBurstiness = nan(E, 1);

for e = 1:E
    qe = qTimeVehPerHour(e, :);
    s = sum(qe);
    m = mean(qe);

    if s > 0
        p = qe / s;
        p = p(p > 0);
        edgeTemporalEntropy(e) = -sum(p .* log(p)) / log(NUM_TIME_BINS);
    end

    if m > 0
        edgeTemporalCV(e) = std(qe, 0, 2) / m;
        edgeTemporalBurstiness(e) = (std(qe, 0, 2) - m) / (std(qe, 0, 2) + m + eps);
    end
end

temporalMeanResidual = nan(NUM_TIME_BINS, 1);
temporalMAEResidual = nan(NUM_TIME_BINS, 1);

for k = 1:NUM_TIME_BINS
    idx = qTimeVehPerHour(:, k) > 0;
    if any(idx)
        rk = qTimeVehPerHour(idx, k) - qPredVehPerHour(idx);
        temporalMeanResidual(k) = mean(rk, "omitnan");
        temporalMAEResidual(k) = mean(abs(rk), "omitnan");
    end
end

valEdges = valEdges(:);
valObsFlow = qMeanVehPerHour(valEdges);
valPredFlow = qPredVehPerHour(valEdges);
valSignedResidual = valPredFlow - valObsFlow;
valAbsResidualOnly = abs(valSignedResidual);
valRelativeAbsResidual = valAbsResidualOnly ./ max(valObsFlow, 1);
valLogResidual = log1p(valPredFlow) - log1p(valObsFlow);
valTargetY = targetY(valEdges);
valLength = edgeLengthM(valEdges);
valCameraExposure = edgeCameraExposure(valEdges);
valNearestCameraDist = nearestCameraDistEdgeKm(valEdges);
valLineDegree = lineDegree(valEdges);
valBearing = edgeBearing(valEdges);
valClassID = classID(valEdges);
valConfidence = reconstructionConfidence(valEdges);
valUncertainty = uncertaintyProxy(valEdges);
valFeatureLeverage = featureLeverage(valEdges);
valNeighborObs = neighborObsAll(valEdges);
valDirectSupport = log1p(edgeDirectCount(valEdges));


valMaskAll = zeros(E, 1);
valMaskAll(valEdges) = 1;

valSignedResidualAll = zeros(E, 1);
valSignedResidualAll(valEdges) = valSignedResidual;

valAbsResidualAllOnly = zeros(E, 1);
valAbsResidualAllOnly(valEdges) = valAbsResidualOnly;

valNeighborCount = A_line * valMaskAll;
valNeighborSignedResidual = (A_line * valSignedResidualAll) ./ max(valNeighborCount, 1);
valNeighborAbsResidual = (A_line * valAbsResidualAllOnly) ./ max(valNeighborCount, 1);

valNeighborSignedResidual(valNeighborCount == 0) = NaN;
valNeighborAbsResidual(valNeighborCount == 0) = NaN;

valNeighborSignedResidualOnly = valNeighborSignedResidual(valEdges);
valNeighborAbsResidualOnly = valNeighborAbsResidual(valEdges);

valStdResidual = (valSignedResidual - mean(valSignedResidual, "omitnan")) ./ ...
                 max(std(valSignedResidual, 0, "omitnan"), eps);

valMeanAgreement = 0.5 * (valPredFlow + valObsFlow);

%% ===================== FIGURE 1 ========================================

fig1 = figure(1); clf(fig1); set(fig1, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
scatter(nodeLon, nodeLat, 4, [0.70 0.70 0.70], "filled"); hold on;
scatter(nodeLon(hasCamera), nodeLat(hasCamera), 10, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(a) Road nodes and camera nodes");
axis equal tight; grid on;

xticks(116.8:0.1:117.3);


nexttile;
scatter(edgeMidLon, edgeMidLat, 8, edgeLengthM, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(b) Edge length distribution in space");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 1000]); cb.Ticks = (0:200:1000);
xticks(116.8:0.1:117.3);

nexttile;
[classCount, classLabels] = groupStringCounts(edgeClassRaw);
[topClassCount, idxTopClass] = topK(classCount, min(12, numel(classCount)));
bar(topClassCount);
set(gca, "XTickLabel", classLabels(idxTopClass), "XTickLabelRotation", 45);
ylabel("Number of edges");
% title("(c) Major OSM road classes");
grid on;

nexttile;
[degUnique, degNodeCount, degCameraShare] = degreeCameraStats(nodeTotalDegree, hasCamera);
yyaxis left;
plot(degUnique, degNodeCount, "-o", "LineWidth", 1.2, "MarkerSize", 3);
ylabel("Number of nodes");
yyaxis right;
plot(degUnique, degCameraShare, "-s", "LineWidth", 1.2, "MarkerSize", 3);
ylabel("Camera-node share");
xlabel("Total directed degree");
% title("(d) Degree distribution and camera share");
grid on;

nexttile;
sampleE = min(E, 1200);
spy(A_line(1:sampleE, 1:sampleE));
% title("(e) Sampled line-graph sparsity");
xlabel("Edge index"); ylabel("Edge index");
xlim([0, 1200]);
xticks(0:400:1200);
ylim([0, 1200]);
yticks(0:400:1200);

nexttile;
camExpByClass = zeros(numClasses, 1);
for c = 1:numClasses
    camExpByClass(c) = mean(edgeCameraExposure(classID == c));
end
[topCamExp, idxCamClass] = topK(camExpByClass, min(12, numel(camExpByClass)));
bar(topCamExp);
set(gca, "XTickLabel", classNames(idxCamClass), "XTickLabelRotation", 45);
ylabel("Mean endpoint camera exposure");
% title("(f) Camera exposure by road class");
grid on;

% sgtitle("Network topology and camera-sensing infrastructure");
applyFigureStyle(fig1, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig1, outputFolder, "Figure_1_network_sensing", SAVE_FIGURES);

%% ===================== FIGURE 2 ========================================

fig2 = figure(2); clf(fig2); set(fig2, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

validTrip = isfinite(durSec) & durSec > 0 & ...
            isfinite(trajLengthM) & trajLengthM > 0 & ...
            isfinite(trajAvgSpeedKmh) & trajAvgSpeedKmh > 0 & trajAvgSpeedKmh < 150;

tripSample = sampleIndex(find(validTrip), 12000);

nexttile;
yyaxis left;
plot(timeAxisHours, depCumulative, "LineWidth", 1.6);
ylabel("Cumulative departure share");
ylim([0 1]);
yyaxis right;
plot(timeAxisHours, cameraCumulative, "LineWidth", 1.4);
ylabel("Cumulative camera-observation share");
ylim([0 1]);
xlabel("Time of day (h)");
% title("(a) Cumulative departure and camera evidence");
xlim([0 24]); grid on;
xticks([0,5,10,15,20,24]);


nexttile;
scatter(durSec(tripSample) / 60, trajLengthM(tripSample) / 1000, ...
        8, trajAvgSpeedKmh(tripSample), "filled");
xlabel("Trip duration (min)");
ylabel("Trip length (km)");
% title("(b) Duration-length-speed manifold");
grid on; 
cb=colorbar;
 clim([0 100]); cb.Ticks = (0:20:100);
xlim([0 400]); 
xticks(0:100:400);
ylim([0 300]); 
yticks(0:50:300);

nexttile;
scatter(trajLengthM(tripSample) / 1000, trajNumPoints(tripSample), ...
        8, durSec(tripSample) / 60, "filled");
xlabel("Trip length (km)");
ylabel("Number of trajectory points");
% title("(c) Trajectory sampling-resolution manifold");
grid on; 
cb=colorbar;
clim([0 300]); cb.Ticks = (0:50:300);
xlim([0 300]); 
xticks(0:50:300);
ylim([0 1000]); 
yticks(0:200:1000);


nexttile;
yyaxis left;
plot(timeAxisHours, meanSpeedByTime, "LineWidth", 1.5);
ylabel("Mean trip speed (km h^{-1})");
yyaxis right;
plot(timeAxisHours, meanLengthByTime, "LineWidth", 1.5);
ylabel("Mean trip length (km)");
xlabel("Time of day (h)");
% title("(d) Time-varying speed and trip length");
xlim([0 24]); grid on;
xticks([0,5,10,15,20,24]);


nexttile;
plot(timeAxisHours, meanTouchByTime, "LineWidth", 1.5); hold on;
plot(timeAxisHours, meanPointsByTime ./ max(meanPointsByTime, [], "omitnan"), "LineWidth", 1.5);
xlabel("Time of day (h)");
ylabel("Normalized trajectory observability");
legend(["Camera-touch ratio", "Normalized point count"], "Location", "best");
% title("(e) Temporal observability signatures");
xlim([0 24]); grid on;
xticks([0,5,10,15,20,24]);

nexttile;
scatter(trajCameraTouchRatio(tripSample), trajAvgSpeedKmh(tripSample), ...
        8, trajLengthM(tripSample) / 1000, "filled");
xlabel("Trajectory camera-touch ratio");
ylabel("Average speed (km h^{-1})");
% title("(f) Observability-speed-length relation");
grid on; 
cb=colorbar;
clim([0 10]); cb.Ticks = (0:2:10);

% sgtitle("Continuous trajectory-level evidence without histogram or bar plots");
applyFigureStyle(fig2, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig2, outputFolder, "Figure_2_continuous_trajectory_diagnostics", SAVE_FIGURES);

%% ===================== FIGURE 3 ========================================

fig3 = figure(3); clf(fig3); set(fig3, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;

validSupportMap = isfinite(edgeLengthM) & isfinite(edgeSinuosity) & isfinite(edgeDirectCount) & ...
                  edgeLengthM > 0 & edgeSinuosity > 0;

if any(validSupportMap)
    xLenMap = log1p(edgeLengthM(validSupportMap));
    ySinMap = edgeSinuosity(validSupportMap);
    zSupportMap = log1p(edgeDirectCount(validSupportMap));

    [xLenGrid, ySinGrid, zMeanSupportGrid] = twoDimensionalBinnedMeanGrid( ...
        xLenMap, ySinMap, zSupportMap, 18, 18);

    imagesc(xLenGrid, ySinGrid, zMeanSupportGrid);
    set(gca, "YDir", "normal");
    xlabel("log(1 + edge length)");
    ylabel("Edge sinuosity");
    % title("(a) Geometry-conditioned direct-transition evidence");
    cb=colorbar;
    xlim([1, 9]);
    xticks(1:9);
ylim([1, 15]);
yticks([1,2,4,6,8,10,12,14,15]);
 clim([0 8]); cb.Ticks = (0:2:8);

    grid on;
else
    text(0.5, 0.5, "No valid edge-geometry support data", ...
         "HorizontalAlignment", "center");
    axis off;
  %  title("(a) Geometry-conditioned direct-transition evidence");
end

nexttile;
[~, topEdgeIdx] = topK(edgeDirectCount, min(60, E));
imagesc(qTimeVehPerHour(topEdgeIdx, :));
xlabel("Time bin"); ylabel("Top-flow edge rank");
% title("(b) Edge-time flow tensor, top edges");
cb=colorbar;
    xlim([1, 280]);
    xticks([1,50,100,150,200,250,280]);
ylim([1, 60]);
yticks([1,10,20,30,40,50,60]);
 clim([0 2500]); cb.Ticks = (0:500:2500);


nexttile;
scatter(nodeLon, nodeLat, 5, [0.75 0.75 0.75], "filled"); hold on;
scatter(nodeLon(hasCamera), nodeLat(hasCamera), 12, log1p(nodeCameraRateVehPerHour(hasCamera)), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(c) Camera node observation intensity");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 8]); cb.Ticks = (0:2:8);
xticks(116.8:0.1:117.3);

nexttile;
cameraRates = nodeCameraRateVehPerHour;
[~, topCamIdxLocal] = topK(cameraRates(cameraNodeIdx), min(60, numCameraNodes));
topCamNodes = cameraNodeIdx(topCamIdxLocal);
imagesc(nodeCameraTimeCount(topCamNodes, :) * (3600 / DT_SECONDS));
xlabel("Time bin"); ylabel("Top camera-node rank");
% title("(d) Camera-time count tensor");
cb=colorbar;
    xlim([1, 280]);
    xticks([1,50,100,150,200,250,280]);
ylim([1, 60]);
yticks([1,10,20,30,40,50,60]);
 clim([0 3000]); cb.Ticks = (0:500:3000);

nexttile;
validSupportTT = edgeDirectCount > 0 & meanEdgeTT > 0 & isfinite(meanEdgeTT);
supportSample = sampleIndex(find(validSupportTT), 10000);
scatter(log1p(edgeDirectCount(supportSample)), meanEdgeTT(supportSample), ...
        8, speedEstKmh(supportSample), "filled");
xlabel("log(1 + direct transition count)");
ylabel("Mean direct transition time (s)");
% title("(e) Support-time-speed evidence geometry");
grid on; 
cb=colorbar;
clim([0 80]); cb.Ticks = (0:20:80);

nexttile;
scatter(directTransitionsByBin, cameraObsByBin, 24, timeAxisHours, "filled");
xlabel("Direct edge transitions per bin");
ylabel("Camera observations per bin");
% title("(f) Camera-edge temporal coupling");
grid on;
cb=colorbar;
clim([0 25]); cb.Ticks = (0:5:25);

% sgtitle("Path-flow tomography evidence from trajectory and camera data");
applyFigureStyle(fig3, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig3, outputFolder, "Figure_3_tomography_inputs", SAVE_FIGURES);

%% ===================== FIGURE 4 ========================================

fig4 = figure(4); clf(fig4); set(fig4, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
scatter(edgeMidLon, edgeMidLat, 8, log1p(qMeanVehPerHour), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(a) Observed mean edge flow");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 6]); cb.Ticks = (0:1:6);
xticks(116.8:0.1:117.3);


nexttile;
scatter(edgeMidLon, edgeMidLat, 8, speedEstKmh, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(b) Estimated link speed");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 100]); cb.Ticks = (0:20:100);
xticks(116.8:0.1:117.3);


nexttile;
scatter(edgeMidLon, edgeMidLat, 8, densityVehPerKm, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(c) Estimated link density");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 20]); cb.Ticks = (0:4:20);
xticks(116.8:0.1:117.3);



nexttile;
scatter(edgeMidLon, edgeMidLat, 8, travelTimeSec, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(d) Estimated link travel time");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 200]); cb.Ticks = (0:40:200);
xticks(116.8:0.1:117.3);



nexttile;
scatter(nodeLon, nodeLat, 8, log1p(absNodeResidual), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(e) Node conservation residual");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 5]); cb.Ticks = (0:1:5);
xticks(116.8:0.1:117.3);



nexttile;
validFD = densityVehPerKm > 0 & speedEstKmh > 0 & ...
          isfinite(densityVehPerKm) & isfinite(speedEstKmh);
scatter(densityVehPerKm(validFD), speedEstKmh(validFD), 8, log1p(qMeanVehPerHour(validFD)), "filled");
xlabel("Density (veh km^{-1})"); ylabel("Speed (km h^{-1})");
% title("(f) Empirical fundamental-diagram view");
grid on; 
cb=colorbar;
 clim([0 6]); cb.Ticks = (0:1:6);

% sgtitle("Physics-informed link-state reconstruction diagnostics");
applyFigureStyle(fig4, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig4, outputFolder, "Figure_4_physical_states", SAVE_FIGURES);

%% ===================== FIGURE 5 ========================================

fig5 = figure(5); clf(fig5); set(fig5, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
plot(1:NUM_EPOCHS, rmseTrainRaw, "LineWidth", 1.2); hold on;
plot(1:NUM_EPOCHS, rmseValRaw, "LineWidth", 1.2);
plot(1:NUM_EPOCHS, rmseTestRaw, "LineWidth", 1.2);
xlabel("Epoch");
ylabel("Raw RMSE (veh h^{-1})");
legend(["Train", "Validation", "Test"], "Location", "best");
% title("(a) Raw flow-RMSE trajectory");
grid on;

nexttile;
plot(1:NUM_EPOCHS, lossTrainRaw, "LineWidth", 1.2); hold on;
plot(1:NUM_EPOCHS, lossValRaw, "LineWidth", 1.2);
plot(1:NUM_EPOCHS, lossTestRaw, "LineWidth", 1.2);
xlabel("Epoch"); ylabel("Raw log-flow MSE");
legend(["Train", "Validation", "Test"], "Location", "best");
% title("(b) Raw train / validation / test loss");
grid on;

nexttile;
plot(1:NUM_EPOCHS, lossValRaw ./ max(lossTrainRaw, eps), "LineWidth", 1.2); hold on;
plot(1:NUM_EPOCHS, lossTestRaw ./ max(lossTrainRaw, eps), "LineWidth", 1.2);
yline(1, "k--", "LineWidth", 0.8);
xlabel("Epoch");
ylabel("Raw loss ratio");
legend(["Validation / train", "Test / train"], "Location", "best");
% title("(c) Raw relative generalization ratio");
grid on;

nexttile;
yyaxis left;
plot(1:NUM_EPOCHS, learningRateRaw, "LineWidth", 1.2);
ylabel("Learning rate");
yyaxis right;
plot(1:NUM_EPOCHS, paramNormRaw, "LineWidth", 1.2);
ylabel("Parameter norm");
xlabel("Epoch");
% title("(d) Optimizer trajectory");
grid on;

nexttile;
plotPredObservedNoLine(qMeanVehPerHour, qPredVehPerHour, trainEdges, valEdges, testEdges);
% title("(e) Predicted versus observed flow");
grid on;

nexttile;
valAbsResidualForFig5 = abs(qPredVehPerHour(valEdges) - qMeanVehPerHour(valEdges));
scatter(edgeMidLon(valEdges), edgeMidLat(valEdges), 12, valAbsResidualForFig5, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(f) Spatial validation residual field");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 100]); cb.Ticks = (0:20:100);
xticks(116.8:0.1:117.3);



% sgtitle("Corrected leakage-free graph neural decoder diagnostics");
applyFigureStyle(fig5, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig5, outputFolder, "Figure_5_corrected_training_diagnostics", SAVE_FIGURES);

%% ===================== FIGURE 6 ========================================

fig6 = figure(6); clf(fig6); set(fig6, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

classMeanPredFlow = zeros(numClasses, 1);
classMeanSpeed = zeros(numClasses, 1);
classMeanLength = zeros(numClasses, 1);
for c = 1:numClasses
    idxC = classID == c;
    classMeanPredFlow(c) = mean(qPredVehPerHour(idxC), "omitnan");
    classMeanSpeed(c) = mean(speedEstKmh(idxC), "omitnan");
    classMeanLength(c) = mean(edgeLengthM(idxC), "omitnan");
end

[~, idxClassFlow] = topK(classMeanPredFlow, min(12, numClasses));

nexttile;
yyaxis left;
plot(1:numel(idxClassFlow), classMeanPredFlow(idxClassFlow), "-o", "LineWidth", 1.3);
ylabel("Mean predicted flow (veh h^{-1})");
yyaxis right;
plot(1:numel(idxClassFlow), classMeanSpeed(idxClassFlow), "-s", "LineWidth", 1.3);
ylabel("Mean speed (km h^{-1})");
set(gca, "XTick", 1:numel(idxClassFlow), ...
         "XTickLabel", classNames(idxClassFlow), ...
         "XTickLabelRotation", 45);
xlabel("Road class rank");
% title("(a) Road-class flow-speed profile");
grid on;

nexttile;
geomSample = sampleIndex((1:E)', 12000);
scatter(edgeSinuosity(geomSample), edgeCurvature(geomSample), ...
        8, log1p(qPredVehPerHour(geomSample)), "filled");
xlabel("Sinuosity");
ylabel("Curvature (rad)");
% title("(b) Geometry-flow manifold");
grid on; 
cb=colorbar; 
xlim([1,16]);
xticks([1,2,4,6,8,10,12,14,16]);
ylim([0,4]);
yticks(0:1:4);
 clim([0 6]); cb.Ticks = (0:1:6);


nexttile;
scatter(lineDegree, qPredVehPerHour, 8, edgeCameraExposure, "filled");
xlabel("Line-graph degree");
ylabel("Predicted flow (veh h^{-1})");
% title("(c) Topological centrality versus flow");
grid on; colorbar;

nexttile;
scatter(edgeMidLon, edgeMidLat, 8, log1p(localFlowDisagreement), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(d) Local graph-flow disagreement");
axis equal tight; grid on; 
cb=colorbar;
 clim([0 6]); cb.Ticks = (0:1:6);
xticks(116.8:0.1:117.3);



nexttile;
nodeSample = sampleIndex((1:N)', 12000);
scatter(nodeInPredFlow(nodeSample), nodeOutPredFlow(nodeSample), ...
        12, nodeCameraRateVehPerHour(nodeSample), "filled");
xlabel("Predicted incoming node flow (veh h^{-1})");
ylabel("Predicted outgoing node flow (veh h^{-1})");
% title("(e) Nodal inflow-outflow reconstruction phase");
grid on; 
cb=colorbar;
 clim([0 1400]); cb.Ticks = (0:200:1400);




nexttile;
[xDist, yFlowDist] = binnedMeanCurve(nearestCameraDistEdgeKm, qPredVehPerHour, 16);
[~, yDisDist] = binnedMeanCurve(nearestCameraDistEdgeKm, localFlowDisagreement, 16);
yyaxis left;
plot(xDist, yFlowDist, "-o", "LineWidth", 1.3);
ylabel("Mean predicted flow (veh h^{-1})");
yyaxis right;
plot(xDist, yDisDist, "-s", "LineWidth", 1.3);
ylabel("Mean local disagreement");
xlabel("Distance to nearest camera (km)");
% title("(f) Camera-distance response curve");
grid on;

% sgtitle("Graph-informed reconstruction and physical-topological diagnostics");
applyFigureStyle(fig6, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig6, outputFolder, "Figure_6_graph_reconstruction_diagnostics", SAVE_FIGURES);

%% ===================== FIGURE 7 ========================================

fig7 = figure(7); clf(fig7); set(fig7, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
scatter(edgeMidLon, edgeMidLat, 8, reconstructionConfidence, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(a) Reconstruction confidence field");
axis equal tight; grid on; 
colorbar;
xticks(116.8:0.1:117.3);


nexttile;
confSample = sampleIndex(observedEdges, 12000);
scatter(reconstructionConfidence(confSample), uncertaintyProxy(confSample), ...
        8, edgeInformationScore(confSample), "filled");
xlabel("Reconstruction confidence");
ylabel("Uncertainty proxy");
% title("(b) Confidence-uncertainty-information phase");
grid on; 
cb=colorbar;
 clim([0 1]); cb.Ticks = (0:0.2:1);



nexttile;
[xInfoR, yResInfo] = binnedMeanCurve(edgeInformationScore(observedEdges), ...
                                     absPredictionResidualAll(observedEdges), 14);
[~, yUncInfo] = binnedMeanCurve(edgeInformationScore(observedEdges), ...
                                uncertaintyProxy(observedEdges), 14);
yyaxis left;
plot(xInfoR, yResInfo, "-o", "LineWidth", 1.4);
ylabel("Mean absolute residual (veh h^{-1})");
yyaxis right;
plot(xInfoR, yUncInfo, "-s", "LineWidth", 1.4);
ylabel("Mean uncertainty proxy");
xlabel("Edge information score");
% title("(c) Information-score residual response");
grid on;

nexttile;
scatter(edgeMidLon, edgeMidLat, 8, uncertaintyProxy, "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(d) Uncertainty proxy field");
axis equal tight; grid on; colorbar;
xticks(116.8:0.1:117.3);


nexttile;
[sortedUnc, orderUnc] = sort(uncertaintyProxy, "descend");
topUncN = min(500, numel(sortedUnc));
plot(1:topUncN, sortedUnc(1:topUncN), "LineWidth", 1.4); hold on;
plot(1:topUncN, reconstructionConfidence(orderUnc(1:topUncN)), "LineWidth", 1.4);
xlabel("Ranked edge index");
ylabel("Normalized score");
legend(["Uncertainty proxy", "Confidence"], "Location", "best");
% title("(e) Ranked uncertainty-confidence contrast");
grid on;

nexttile;
[xConfQ, q25Conf, q50Conf, q75Conf] = binnedQuantileCurve( ...
    reconstructionConfidence(observedEdges), ...
    absPredictionResidualAll(observedEdges), 14);
plot(xConfQ, q50Conf, "-o", "LineWidth", 1.4); hold on;
plot(xConfQ, q25Conf, "--", "LineWidth", 1.0);
plot(xConfQ, q75Conf, "--", "LineWidth", 1.0);
xlabel("Reconstruction confidence");
ylabel("Absolute residual quantile (veh h^{-1})");
legend(["Median", "25th percentile", "75th percentile"], "Location", "best");
% title("(f) Confidence-conditioned residual envelope");
grid on;


% sgtitle("Observation confidence and uncertainty diagnostics");
applyFigureStyle(fig7, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig7, outputFolder, "Figure_7_confidence_uncertainty_diagnostics", SAVE_FIGURES);

%% ===================== FIGURE 8 ========================================

fig8 = figure(8); clf(fig8); set(fig8, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
yyaxis left;
plot(timeAxisHours, activeEdgeShareByTime, "LineWidth", 1.4);
ylabel("Active edge share");
yyaxis right;
plot(timeAxisHours, networkFlowByTime, "LineWidth", 1.4);
ylabel("Network flow (veh h^{-1})");
xlabel("Time of day (h)");
% title("(a) Temporal active-edge and network-flow process");
xlim([0 24]); grid on;
xticks([0,5,10,15,20,24]);


nexttile;
yyaxis left;
plot(timeAxisHours, flowHHIByTime, "LineWidth", 1.4);
ylabel("Flow concentration HHI");
yyaxis right;
plot(timeAxisHours, meanActiveFlowByTime, "LineWidth", 1.4);
ylabel("Mean active-edge flow (veh h^{-1})");
ylim([0, 200]);
yticks(0:50:200);

xlabel("Time of day (h)");
%  title("(b) Temporal flow concentration and active intensity");
xlim([0 24]); grid on;
xticks([0,5,10,15,20,24]);


nexttile;
yyaxis left;
plot(autoLag * DT_SECONDS / 60, flowAutocorr, "-o", "LineWidth", 1.3);
ylabel("Network-flow autocorrelation");
yyaxis right;
plot(autoLag * DT_SECONDS / 60, activeShareAutocorr, "-s", "LineWidth", 1.3);
ylabel("Active-edge-share autocorrelation");
xlabel("Lag (min)");
% title("(c) Temporal autocorrelation structure");
grid on;

nexttile;
phaseValid = isfinite(networkFlowByTime(1:end-1)) & isfinite(networkFlowByTime(2:end));
scatter(networkFlowByTime(find(phaseValid)), ...
        networkFlowByTime(find(phaseValid) + 1), ...
        24, activeEdgeShareByTime(find(phaseValid)), "filled");
xlabel("Network flow at t (veh h^{-1})");
ylabel("Network flow at t+1 (veh h^{-1})");
ylim([0, 2e6]);
yticks(0:0.5e6:2e6);
% title("(d) Network-flow temporal phase portrait");
grid on; 
cb=colorbar;
 clim([0 0.4]); cb.Ticks = (0:0.1:0.4);

nexttile;
imagesc(featureCorr);
axis square;
cb=colorbar;
set(gca, "XTick", 1:numel(contFeatureNames), ...
         "XTickLabel", contFeatureNames, ...
         "XTickLabelRotation", 60);
set(gca, "YTick", 1:numel(contFeatureNames), ...
         "YTickLabel", contFeatureNames);
set(gca, "TickLabelInterpreter", "none");
% title("(e) Continuous-feature correlation matrix");
 clim([0 1]); cb.Ticks = (0:0.2:1);


nexttile;
[xTarTrain, fTarTrain] = empiricalCDF(targetY(trainEdges));
[xTarVal, fTarVal] = empiricalCDF(targetY(valEdges));
[xTarTest, fTarTest] = empiricalCDF(targetY(testEdges));
plot(xTarTrain, fTarTrain, "LineWidth", 1.4); hold on;
plot(xTarVal, fTarVal, "LineWidth", 1.4);
plot(xTarTest, fTarTest, "LineWidth", 1.4);
xlabel("Normalized log-flow target");
ylabel("Empirical CDF");
legend(["Train", "Validation", "Test"], "Location", "best");
% title("(f) Split-wise target-space coverage");
grid on;

% sgtitle("Temporal-network interaction and feature-space diagnostics");
applyFigureStyle(fig8, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig8, outputFolder, "Figure_8_temporal_feature_diagnostics", SAVE_FIGURES);

%% ===================== FIGURE 9 ========================================

fig9 = figure(9); clf(fig9); set(fig9, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

candidateNodes = find(~hasCamera);
existingCameraNodes = find(hasCamera);

nexttile;
scatter(nodeLon(candidateNodes), nodeLat(candidateNodes), ...
        10, nodeMarginalCameraValue(candidateNodes), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(a) Add-camera marginal value field");
axis equal tight; grid on; 
cb=colorbar;
xticks(116.8:0.1:117.3);
 clim([0 0.2]); cb.Ticks = (0:0.04:0.2);

nexttile;
scatter(nodeLon(existingCameraNodes), nodeLat(existingCameraNodes), ...
        12, nodeCameraVulnerability(existingCameraNodes), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(b) Existing-camera vulnerability field");
axis equal tight; grid on; 
cb=colorbar;
xticks(116.8:0.1:117.3);
 clim([0 1]); cb.Ticks = (0:0.2:1);


nexttile;
[rankGain, ~] = topK(nodeMarginalCameraValue(candidateNodes), min(300, numel(candidateNodes)));
[rankVuln, ~] = topK(nodeCameraVulnerability(existingCameraNodes), min(300, numel(existingCameraNodes)));
plot(1:numel(rankGain), rankGain, "LineWidth", 1.4); hold on;
plot(1:numel(rankVuln), rankVuln, "LineWidth", 1.4);
xlabel("Rank");
ylabel("Normalized score");
legend(["Add-camera value", "Existing-camera vulnerability"], "Location", "best");
% title("(c) Rank-decay of sensing decisions");
grid on;

nexttile;
candDecisionSample = sampleIndex(candidateNodes, 12000);
scatter(nodeTotalDegree(candDecisionSample), ...
        nodeMarginalCameraValue(candDecisionSample), ...
        12, nodeThroughputPred(candDecisionSample), "filled");
xlabel("Candidate-node total degree");
ylabel("Add-camera marginal value");
% title("(d) Candidate degree-value-throughput tradeoff");
grid on; 
cb=colorbar;
 clim([0 2000]); cb.Ticks = (0:400:2000);
xlim([0, 18]);
xticks(0:3:18);


nexttile;
candSample = sampleIndex(candidateNodes, 12000);
scatter(nearestCameraDistNodeKm(candSample), ...
        nodeThroughputPred(candSample), ...
        12, nodeMarginalCameraValue(candSample), "filled");
xlabel("Distance to nearest camera (km)");
ylabel("Predicted node throughput (veh h^{-1})");
% title("(e) Candidate gap-throughput-value phase");
grid on; 
cb=colorbar;
 clim([0 0.6]); cb.Ticks = (0:0.1:0.6);


nexttile;
existingRates = nodeCameraRateVehPerHour(existingCameraNodes);
[sortedExistingRate, idxExistingRate] = sort(existingRates, "descend");
sortedExistingNodes = existingCameraNodes(idxExistingRate);
topExistingN = min(300, numel(sortedExistingNodes));
cumObsShare = cumsum(sortedExistingRate(1:topExistingN)) / max(sum(existingRates), eps);
cumThroughputShare = cumsum(nodeThroughputPred(sortedExistingNodes(1:topExistingN))) / ...
                     max(sum(nodeThroughputPred(existingCameraNodes)), eps);
plot(1:topExistingN, cumObsShare, "LineWidth", 1.4); hold on;
plot(1:topExistingN, cumThroughputShare, "LineWidth", 1.4);
xlabel("Top existing cameras ranked by observation rate");
ylabel("Cumulative share");
legend(["Camera observation share", "Node throughput share"], "Location", "best");
% title("(f) Existing-camera coverage-efficiency curve");
grid on;

% sgtitle("Camera infrastructure decision-support diagnostics");
applyFigureStyle(fig9, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig9, outputFolder, "Figure_9_camera_decision_support", SAVE_FIGURES);

%% ===================== FIGURE 10 =======================================

fig10 = figure(10); clf(fig10); set(fig10, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

temporalEdgeSample = sampleIndex(find(edgePeakFlow > 0), 12000);

nexttile;
scatter(edgeMidLon(temporalEdgeSample), edgeMidLat(temporalEdgeSample), ...
        8, edgePeakHour(temporalEdgeSample), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(a) Edge peak-flow hour field");
axis equal tight; grid on; 
cb=colorbar;
xticks(116.8:0.1:117.3);
 clim([0 20]); cb.Ticks = (0:4:20);



nexttile;
scatter(edgeMidLon(temporalEdgeSample), edgeMidLat(temporalEdgeSample), ...
        8, edgeTemporalEntropy(temporalEdgeSample), "filled");
xlabel("Longitude"); ylabel("Latitude");
% title("(b) Edge temporal-flow entropy field");
axis equal tight; grid on; 
cb=colorbar;
xticks(116.8:0.1:117.3);
 clim([0 1]); cb.Ticks = (0:0.2:1);

nexttile;
scatter(edgePeakHour(temporalEdgeSample), ...
        edgeTemporalBurstiness(temporalEdgeSample), ...
        8, log1p(qMeanVehPerHour(temporalEdgeSample)), "filled");
xlabel("Peak-flow hour");
ylabel("Temporal burstiness");
% title("(c) Peak-time burstiness-flow relation");
grid on; 
cb=colorbar;
 clim([0 6]); cb.Ticks = (0:1:6);
xlim([0, 24]);
xticks([0,5,10,15,20,24]);


nexttile;
validLoop = isfinite(networkFlowByTime) & isfinite(meanSpeedByTime);
scatter(networkFlowByTime(validLoop), meanSpeedByTime(validLoop), ...
        28, timeAxisHours(validLoop), "filled");
xlabel("Network flow (veh h^{-1})");
ylabel("Mean trip speed (km h^{-1})");
% title("(d) Diurnal network flow-speed loop");
grid on; 
cb=colorbar;
 clim([0 20]); cb.Ticks = (0:4:20);



nexttile;
yyaxis left;
plot(timeAxisHours, temporalMeanResidual, "LineWidth", 1.4);
ylabel("Mean temporal residual (veh h^{-1})");
yyaxis right;
plot(timeAxisHours, temporalMAEResidual, "LineWidth", 1.4);
ylabel("Temporal MAE (veh h^{-1})");
xlabel("Time of day (h)");
% title("(e) Time-resolved reconstruction residual");
xlim([0, 24]);
xticks([0,5,10,15,20,24]);
grid on;


nexttile;
validBurst = isfinite(edgeTemporalCV) & qMeanVehPerHour > 0;
burstSample = sampleIndex(find(validBurst), 12000);
scatter(qMeanVehPerHour(burstSample), edgeTemporalCV(burstSample), ...
        8, edgeCameraExposure(burstSample), "filled");
xlabel("Mean edge flow (veh h^{-1})");
ylabel("Temporal coefficient of variation");
% title("(f) Mean-flow temporal-variability structure");
grid on; colorbar;

% sgtitle("Temporal heterogeneity and dynamic reconstruction diagnostics");
applyFigureStyle(fig10, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig10, outputFolder, "Figure_10_temporal_heterogeneity", SAVE_FIGURES);

%% ===================== FIGURE 11: VALIDATION DIAGNOSTICS ===============

fig11 = figure(11); clf(fig11); set(fig11, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
[xValPredBin, yValObsBin] = binnedMeanCurve(valPredFlow, valObsFlow, 14);
[~, yValAbsBin] = binnedMeanCurve(valPredFlow, valAbsResidualOnly, 14);
yyaxis left;
plot(xValPredBin, yValObsBin, "-o", "LineWidth", 1.4);
ylabel("Mean observed flow (veh h^{-1})");
yyaxis right;
plot(xValPredBin, yValAbsBin, "-s", "LineWidth", 1.4);
ylabel("Mean validation absolute residual");
xlabel("Predicted-flow bin center (veh h^{-1})");
% title("(a) Validation predicted-flow calibration bins");
grid on;

nexttile;
[xValPredQ, q25Val, q50Val, q75Val] = binnedQuantileCurve( ...
    valPredFlow, valSignedResidual, 14);
plot(xValPredQ, q50Val, "-o", "LineWidth", 1.4); hold on;
plot(xValPredQ, q25Val, "--", "LineWidth", 1.0);
plot(xValPredQ, q75Val, "--", "LineWidth", 1.0);
yline(0, "k--", "LineWidth", 0.8);
xlabel("Predicted-flow bin center (veh h^{-1})");
ylabel("Signed validation residual (veh h^{-1})");
legend(["Median", "25th percentile", "75th percentile"], "Location", "best");
% title("(b) Validation signed-residual envelope");
grid on;

nexttile;
[xLenVal, yRelLenVal] = binnedMeanCurve(valLength, valRelativeAbsResidual, 14);
[~, yAbsLenVal] = binnedMeanCurve(valLength, valAbsResidualOnly, 14);
yyaxis left;
plot(xLenVal, yRelLenVal, "-o", "LineWidth", 1.4);
ylabel("Mean relative absolute error");
yyaxis right;
plot(xLenVal, yAbsLenVal, "-s", "LineWidth", 1.4);
ylabel("Mean absolute error (veh h^{-1})");
xlabel("Validation edge length (m)");
% title("(c) Length-conditioned validation error");
grid on;

nexttile;
[xDistVal, yAbsDistVal] = binnedMeanCurve(valNearestCameraDist, valAbsResidualOnly, 14);
[~, yBiasDistVal] = binnedMeanCurve(valNearestCameraDist, valSignedResidual, 14);
yyaxis left;
plot(xDistVal, yAbsDistVal, "-o", "LineWidth", 1.4);
ylabel("Mean absolute residual (veh h^{-1})");
yyaxis right;
plot(xDistVal, yBiasDistVal, "-s", "LineWidth", 1.4);
ylabel("Mean signed residual (veh h^{-1})");
xlabel("Distance to nearest camera (km)");
% title("(d) Camera-distance validation bias");
grid on;

nexttile;
speedVal = speedEstKmh(valEdges);
[xSpeedGrid, yFlowGrid, zErrGrid] = twoDimensionalBinnedMeanGrid( ...
    speedVal, valObsFlow, valAbsResidualOnly, 18, 18);
imagesc(xSpeedGrid, yFlowGrid, zErrGrid);
set(gca, "YDir", "normal");
xlabel("Estimated speed (km h^{-1})");
ylabel("Observed validation flow (veh h^{-1})");
% title("(e) Speed-flow validation MAE surface");
cb=colorbar;
xlim([5,115]);
xticks([5,10,20,40,60,80,100,115]);
ylim([0, 650]);
yticks([0,150,300,450,600,650]);
 clim([0 350]); cb.Ticks = (0:50:350);

nexttile;
[thetaMidVal, thetaErrVal] = circularBinnedMean(valBearing, valAbsResidualOnly, 18);

polarplot([thetaMidVal; thetaMidVal(1)], ...
          [thetaErrVal; thetaErrVal(1)], ...
          "-o", "LineWidth", 1.3);

pax = gca;

set(pax, ...
    "FontName", FIG_FONT_NAME, ...
    "FontSize", 16, ...
    "LineWidth", 1.3);

% title("(f) Directional validation-error profile");

% sgtitle("Validation-set error decomposition diagnostics");
applyFigureStyle(fig11, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig11, outputFolder, "Figure_11_validation_error_decomposition", SAVE_FIGURES);

%% ===================== FIGURE 12: VALIDATION DIAGNOSTICS ===============

fig12 = figure(12); clf(fig12); set(fig12, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

nexttile;
valLeverageSample = sampleIndex((1:numel(valEdges))', min(12000, numel(valEdges)));
scatter(valFeatureLeverage(valLeverageSample), ...
        valAbsResidualOnly(valLeverageSample), ...
        12, valConfidence(valLeverageSample), "filled");
xlabel("Validation feature-space leverage proxy");
ylabel("Absolute residual (veh h^{-1})");
% title("(a) Validation leverage-error-confidence phase");
grid on; 
cb=colorbar;
 clim([0 1]); cb.Ticks = (0:0.2:1);

nexttile;
[xTargetVal, yAbsTargetVal] = binnedMeanCurve(valTargetY, valAbsResidualOnly, 14);
[~, yOverTargetVal] = binnedMeanCurve(valTargetY, double(valSignedResidual > 0), 14);
yyaxis left;
plot(xTargetVal, yAbsTargetVal, "-o", "LineWidth", 1.4);
ylabel("Mean absolute residual (veh h^{-1})");
yyaxis right;
plot(xTargetVal, yOverTargetVal, "-s", "LineWidth", 1.4);
ylabel("Overprediction share");
xlabel("Normalized log-flow target");
% title("(b) Target-scale validation overprediction");
grid on;

nexttile;
valClassCounts = accumarray(valClassID, 1, [numClasses, 1], @sum, 0);
[~, idxValClassRank] = topK(valClassCounts, min(12, numClasses));
classValMAE = nan(numel(idxValClassRank), 1);
classValBias = nan(numel(idxValClassRank), 1);
for i = 1:numel(idxValClassRank)
    idx = valClassID == idxValClassRank(i);
    classValMAE(i) = mean(valAbsResidualOnly(idx), "omitnan");
    classValBias(i) = mean(valSignedResidual(idx), "omitnan");
end
yyaxis left;
plot(1:numel(idxValClassRank), classValMAE, "-o", "LineWidth", 1.4);
ylabel("Class-wise validation MAE");
ylim([0,40]);
yticks(0:10:40);
yyaxis right;
plot(1:numel(idxValClassRank), classValBias, "-s", "LineWidth", 1.4);
ylabel("Class-wise validation bias");
set(gca, "XTick", 1:numel(idxValClassRank), ...
         "XTickLabel", classNames(idxValClassRank), ...
         "XTickLabelRotation", 45);
% title("(c) Road-class validation error profile");
grid on;


nexttile;
agreementSample = sampleIndex((1:numel(valEdges))', min(12000, numel(valEdges)));
agreementBiasMean = mean(valSignedResidual, "omitnan");
agreementBiasStd = std(valSignedResidual, 0, "omitnan");
upperLoA = agreementBiasMean + 1.96 * agreementBiasStd;
lowerLoA = agreementBiasMean - 1.96 * agreementBiasStd;
scatter(valMeanAgreement(agreementSample), ...
        valSignedResidual(agreementSample), ...
        12, valConfidence(agreementSample), "filled"); hold on;
yline(agreementBiasMean, "-", "LineWidth", 1.2);
yline(upperLoA, "--", "LineWidth", 1.0);
yline(lowerLoA, "--", "LineWidth", 1.0);
xlabel("Mean of predicted and observed flow (veh h^{-1})");
ylabel("Predicted - observed flow (veh h^{-1})");
% title("(d) Validation Bland-Altman agreement");
grid on; 
cb=colorbar;
 clim([0 1]); cb.Ticks = (0:0.2:1);


nexttile;
topHeatClasses = idxValClassRank;
valHeat = nan(numel(topHeatClasses), numel(unique(valCameraExposure)));
exposureLevels = unique(valCameraExposure);
for i = 1:numel(topHeatClasses)
    for j = 1:numel(exposureLevels)
        idx = valClassID == topHeatClasses(i) & valCameraExposure == exposureLevels(j);
        if any(idx)
            valHeat(i, j) = mean(valAbsResidualOnly(idx), "omitnan");
        end
    end
end
imagesc(exposureLevels, 1:numel(topHeatClasses), valHeat);
cb=colorbar;
 clim([0 80]); cb.Ticks = (0:20:80);
set(gca, "YTick", 1:numel(topHeatClasses), ...
         "YTickLabel", classNames(topHeatClasses), ...
         "TickLabelInterpreter", "none");
xlabel("Endpoint camera exposure");
ylabel("Road class");
% title("(e) Validation MAE heatmap by class and exposure");


nexttile;
valInfluenceProxy = normalize01(valAbsResidualOnly) .* normalize01(valFeatureLeverage) .* ...
                    (1 + normalize01(valUncertainty));
[sortedInfluence, idxInf] = sort(valInfluenceProxy, "descend");
topInfN = min(250, numel(sortedInfluence));
plot(1:topInfN, sortedInfluence(1:topInfN), "LineWidth", 1.4); hold on;
plot(1:topInfN, normalize01(valAbsResidualOnly(idxInf(1:topInfN))), "LineWidth", 1.4);
plot(1:topInfN, normalize01(valFeatureLeverage(idxInf(1:topInfN))), "LineWidth", 1.4);
xlabel("Ranked validation edge");
ylabel("Normalized score");
legend(["Influence proxy", "Abs. residual", "Feature leverage"], "Location", "best");
% title("(f) Validation influence-proxy ranking");
grid on;

% sgtitle("Validation-set structural generalization diagnostics");
applyFigureStyle(fig12, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig12, outputFolder, "Figure_12_validation_structural_generalization", SAVE_FIGURES);

%% ===================== FIGURE 13: VALIDATION GROUP =================

fig13 = figure(13); clf(fig13); set(fig13, 'Color', 'w');
tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

validValNeighbor = isfinite(valNeighborSignedResidualOnly) & ...
                   isfinite(valNeighborAbsResidualOnly);


nexttile;
valTopoSample = sampleIndex(find(validValNeighbor), min(12000, nnz(validValNeighbor)));
scatter(valSignedResidual(valTopoSample), ...
        valNeighborSignedResidualOnly(valTopoSample), ...
        12, valLineDegree(valTopoSample), "filled");
xlabel("Validation signed residual (veh h^{-1})");
ylabel("Neighbor-mean signed residual (veh h^{-1})");
% title("(a) Validation residual line-graph lag");
grid on; 
cb=colorbar;
 clim([0 10]); cb.Ticks = (0:2:10);


nexttile;
sameSignFlag = double(sign(valSignedResidual) == sign(valNeighborSignedResidualOnly));
sameSignFlag(~validValNeighbor) = NaN;

residualContrast = abs(valSignedResidual - valNeighborSignedResidualOnly);
residualContrast(~validValNeighbor) = NaN;

[xNeighAbs, ySameSign] = binnedMeanCurve(valNeighborAbsResidualOnly, sameSignFlag, 14);
[~, yContrast] = binnedMeanCurve(valNeighborAbsResidualOnly, residualContrast, 14);

yyaxis left;
plot(xNeighAbs, ySameSign, "-o", "LineWidth", 1.4);
ylabel("Residual sign-coherence probability");

yyaxis right;
plot(xNeighAbs, yContrast, "-s", "LineWidth", 1.4);
ylabel("Mean residual contrast (veh h^{-1})");

xlabel("Neighbor-mean absolute residual (veh h^{-1})");
% title("(b) Neighborhood residual sign-coherence");
grid on;


nexttile;
[xDirectSupportVal, yAbsByDirectSupport] = binnedMeanCurve(valDirectSupport, valAbsResidualOnly, 14);
[~, yNeighborByDirectSupport] = binnedMeanCurve(valDirectSupport, valNeighborObs, 14);

yyaxis left;
plot(xDirectSupportVal, yAbsByDirectSupport, "-o", "LineWidth", 1.4);
ylabel("Mean absolute residual (veh h^{-1})");

yyaxis right;
plot(xDirectSupportVal, yNeighborByDirectSupport, "-s", "LineWidth", 1.4);
ylabel("Mean neighbor observation coverage");

xlabel("log(1 + validation direct support)");
% title("(c) Support-driven residual attenuation");
grid on;

nexttile;
skewVal = nan(numel(idxValClassRank), 1);
kurtVal = nan(numel(idxValClassRank), 1);
for i = 1:numel(idxValClassRank)
    idx = valClassID == idxValClassRank(i);
    r = valSignedResidual(idx);
    r = r(isfinite(r));
    if numel(r) >= 4
        rc = r - mean(r);
        sr = std(r);
        if sr > 0
            skewVal(i) = mean((rc / sr) .^ 3);
            kurtVal(i) = mean((rc / sr) .^ 4);
        end
    end
end
yyaxis left;
plot(1:numel(idxValClassRank), skewVal, "-o", "LineWidth", 1.4);
ylabel("Residual skewness");
ylim([-7, 1]);
yticks(-7:1:1);

yyaxis right;
plot(1:numel(idxValClassRank), kurtVal, "-s", "LineWidth", 1.4);
ylabel("Residual kurtosis");
set(gca, "XTick", 1:numel(idxValClassRank), ...
         "XTickLabel", classNames(idxValClassRank), ...
         "XTickLabelRotation", 45);
% title("(d) Class-wise residual shape statistics");
grid on;


nexttile;
[xTopoGrid, yUncGrid, zTopoUncErrGrid] = twoDimensionalBinnedMeanGrid( ...
    valLineDegree, valUncertainty, valAbsResidualOnly, 18, 18);
imagesc(xTopoGrid, yUncGrid, zTopoUncErrGrid);
set(gca, "YDir", "normal");
xlabel("Validation line-graph degree");
ylabel("Validation uncertainty proxy");
% title("(e) Topology-uncertainty MAE surface");
cb=colorbar;
 clim([0 160]); cb.Ticks = (0:40:160);
ylim([0.05, 0.6]);
yticks([0.05,0.1,0.2,0.3,0.4,0.5,0.6]);


nexttile;

[xNeiObsGrid2, yConfGrid2, zNeiConfRelErrGrid] = twoDimensionalBinnedMeanGrid( ...
    valNeighborObs, valConfidence, valRelativeAbsResidual, 18, 18);

imagesc(xNeiObsGrid2, yConfGrid2, zNeiConfRelErrGrid);
set(gca, "YDir", "normal");

xlabel("Neighbor observation coverage");
ylabel("Validation reconstruction confidence");
% title("(f) Observation-confidence relative-error surface");
cb=colorbar;
 clim([0 16]); cb.Ticks = (0:2:16);
ylim([0.15, 0.95]);
yticks([0.15,0.3,0.45,0.6,0.75,0.9,0.95]);

% sgtitle("Validation residual topology and error-mechanism diagnostics");
applyFigureStyle(fig13, FIG_FONT_NAME, FIG_FONT_SIZE);
saveFigureIfNeeded(fig13, outputFolder, "Figure_13_validation_residual_topology", SAVE_FIGURES);
%% ===================== FINAL SUMMARY ===================================

fprintf("\n=== Corrected Summary ===\n");
fprintf("Nodes: %d\n", N);
fprintf("Edges: %d\n", E);
fprintf("Camera nodes: %d\n", numCameraNodes);
fprintf("Processed trajectories: %d\n", processedTraj);
fprintf("Matched direct transitions: %d\n", matchedTransitions);
fprintf("Unmatched transitions: %d\n", unmatchedTransitions);
fprintf("Observed supervised edges: %d\n", numel(observedEdges));
fprintf("Final train loss, raw log-flow MSE: %.6g\n", lossTrainRaw(end));
fprintf("Final validation loss, raw log-flow MSE: %.6g\n", lossValRaw(end));
fprintf("Final test loss, raw log-flow MSE: %.6g\n", lossTestRaw(end));
fprintf("Train RMSE: %.4f veh/h\n", trainRMSE);
fprintf("Validation RMSE: %.4f veh/h\n", valRMSE);
fprintf("Test RMSE: %.4f veh/h\n", testRMSE);
fprintf("Train MAE: %.4f veh/h\n", trainMAE);
fprintf("Validation MAE: %.4f veh/h\n", valMAE);
fprintf("Test MAE: %.4f veh/h\n", testMAE);

if SAVE_FIGURES
    fprintf("Figures saved to folder: %s\n", outputFolder);
end

fprintf("Done.\n");

%% ===================== LOCAL FUNCTIONS =================================

function [trainEdges, valEdges, testEdges] = stratifiedEdgeSplit(observedEdges, qFlow, cameraExposure, trainRatio, valRatio, seed)
    rng(seed);

    observedEdges = observedEdges(:);
    y = log1p(qFlow(observedEdges));
    y(~isfinite(y)) = 0;

    nFlowBins = 6;
    flowEdges = localQuantileVector(y, linspace(0, 1, nFlowBins + 1));
    flowEdges(1) = -inf;
    flowEdges(end) = inf;

    flowBin = discretize(y, flowEdges);
    flowBin(isnan(flowBin)) = 1;

    camBin = round(cameraExposure(observedEdges) * 2) + 1;
    camBin(camBin < 1) = 1;
    camBin(camBin > 3) = 3;

    strata = flowBin(:) * 10 + camBin(:);
    uniqueStrata = unique(strata);

    trainEdges = [];
    valEdges = [];
    testEdges = [];

    for i = 1:numel(uniqueStrata)
        idx = find(strata == uniqueStrata(i));
        idx = idx(randperm(numel(idx)));

        groupEdges = observedEdges(idx);
        ng = numel(groupEdges);

        if ng <= 2
            trainEdges = [trainEdges; groupEdges(:)];
            continue;
        end

        nTrain = max(1, floor(trainRatio * ng));
        nVal = max(1, floor(valRatio * ng));

        if nTrain + nVal >= ng
            nVal = max(0, ng - nTrain - 1);
        end

        nTest = ng - nTrain - nVal;

        trainEdges = [trainEdges; groupEdges(1:nTrain)];

        if nVal > 0
            valEdges = [valEdges; groupEdges(nTrain+1:nTrain+nVal)];
        end

        if nTest > 0
            testEdges = [testEdges; groupEdges(nTrain+nVal+1:end)];
        end
    end

    trainEdges = unique(trainEdges);
    valEdges = unique(valEdges);
    testEdges = unique(testEdges);

    allSplit = [trainEdges; valEdges; testEdges];
    missing = setdiff(observedEdges, allSplit);

    if ~isempty(missing)
        trainEdges = [trainEdges; missing(:)];
    end

    if isempty(valEdges)
        p = trainEdges(randperm(numel(trainEdges), max(1, round(0.1 * numel(trainEdges)))));
        valEdges = p(:);
        trainEdges = setdiff(trainEdges, valEdges);
    end

    if isempty(testEdges)
        p = trainEdges(randperm(numel(trainEdges), max(1, round(0.1 * numel(trainEdges)))));
        testEdges = p(:);
        trainEdges = setdiff(trainEdges, testEdges);
    end
end

function [nodeIDs, times] = parseTrajectoryPoints(pointString)
    if ismissing(pointString)
        nodeIDs = [];
        times = [];
        return;
    end

    s = char(pointString);

    if isempty(s)
        nodeIDs = [];
        times = [];
        return;
    end

    C = textscan(s, "%f-%f", "Delimiter", "_");

    if numel(C) < 2 || isempty(C{1}) || isempty(C{2}) || numel(C{1}) ~= numel(C{2})
        tok = split(string(s), "_");
        two = split(tok, "-");

        if size(two, 2) < 2
            nodeIDs = [];
            times = [];
            return;
        end

        nodeIDs = str2double(two(:, 1));
        times = str2double(two(:, 2));
    else
        nodeIDs = C{1};
        times = C{2};
    end

    valid = isfinite(nodeIDs) & isfinite(times);
    nodeIDs = nodeIDs(valid);
    times = times(valid);
end

function [sinuosity, curvature, bearing] = computeGeometryMetrics(geomString)
    if ismissing(geomString)
        sinuosity = 1;
        curvature = 0;
        bearing = 0;
        return;
    end

    s = string(geomString);

    if strlength(s) == 0
        sinuosity = 1;
        curvature = 0;
        bearing = 0;
        return;
    end

    pts = split(s, "_");
    xy = split(pts, "-");

    if size(xy, 2) < 2 || size(xy, 1) < 2
        sinuosity = 1;
        curvature = 0;
        bearing = 0;
        return;
    end

    lon = str2double(xy(:, 1));
    lat = str2double(xy(:, 2));

    valid = isfinite(lon) & isfinite(lat);
    lon = lon(valid);
    lat = lat(valid);

    if numel(lon) < 2
        sinuosity = 1;
        curvature = 0;
        bearing = 0;
        return;
    end

    segDistKm = haversineKm(lat(1:end-1), lon(1:end-1), lat(2:end), lon(2:end));
    polyDistKm = sum(segDistKm);

    directKm = haversineKm(lat(1), lon(1), lat(end), lon(end));

    if directKm > 1e-9
        sinuosity = polyDistKm / directKm;
    else
        sinuosity = 1;
    end

    bearing = bearingRad(lat(1), lon(1), lat(end), lon(end));

    if numel(lon) >= 3
        b = bearingRad(lat(1:end-1), lon(1:end-1), lat(2:end), lon(2:end));
        db = abs(atan2(sin(diff(b)), cos(diff(b))));
        curvature = mean(db, "omitnan");
    else
        curvature = 0;
    end

    if ~isfinite(sinuosity)
        sinuosity = 1;
    end

    if ~isfinite(curvature)
        curvature = 0;
    end

    if ~isfinite(bearing)
        bearing = 0;
    end
end

function dKm = haversineKm(lat1, lon1, lat2, lon2)
    R = 6371.0088;
    deg = pi / 180;

    lat1 = lat1 * deg;
    lon1 = lon1 * deg;
    lat2 = lat2 * deg;
    lon2 = lon2 * deg;

    dLat = lat2 - lat1;
    dLon = lon2 - lon1;

    a = sin(dLat / 2) .^ 2 + cos(lat1) .* cos(lat2) .* sin(dLon / 2) .^ 2;
    c = 2 * atan2(sqrt(a), sqrt(max(1 - a, 0)));

    dKm = R * c;
end

function b = bearingRad(lat1, lon1, lat2, lon2)
    deg = pi / 180;

    lat1 = lat1 * deg;
    lon1 = lon1 * deg;
    lat2 = lat2 * deg;
    lon2 = lon2 * deg;

    dLon = lon2 - lon1;

    y = sin(dLon) .* cos(lat2);
    x = cos(lat1) .* sin(lat2) - sin(lat1) .* cos(lat2) .* cos(dLon);

    b = atan2(y, x);
end

function nLines = countTextLines(fileName)
    fid = fopen(fileName, "r");

    if fid < 0
        error("Cannot open file: %s", fileName);
    end

    nLines = 0;
    blockSize = 1024 * 1024;

    while ~feof(fid)
        data = fread(fid, blockSize, "*char")';
        nLines = nLines + sum(data == newline);
    end

    fclose(fid);
end

function y = softplusStable(x)
    y = max(x, 0) + log1p(exp(-abs(x)));
end

function y = sigmoidStable(x)
    y = 1 ./ (1 + exp(-x));
end

function x = inverseSoftplus(y)
    y = max(y, 1e-12);
    x = log(expm1(y));

    bad = ~isfinite(x);

    if any(bad)
        x(bad) = log(y(bad) + eps);
    end
end

function p = localPercentile(x, pct)
    x = x(isfinite(x));

    if isempty(x)
        p = NaN;
        return;
    end

    x = sort(x(:));
    n = numel(x);

    if n == 1
        p = x;
        return;
    end

    pos = 1 + (pct / 100) * (n - 1);
    lo = floor(pos);
    hi = ceil(pos);

    if lo == hi
        p = x(lo);
    else
        w = pos - lo;
        p = (1 - w) * x(lo) + w * x(hi);
    end
end

function q = localQuantileVector(x, probs)
    x = x(isfinite(x));
    x = sort(x(:));

    if isempty(x)
        q = nan(size(probs));
        return;
    end

    n = numel(x);
    q = zeros(size(probs));

    for i = 1:numel(probs)
        p = probs(i);
        p = min(max(p, 0), 1);

        pos = 1 + p * (n - 1);
        lo = floor(pos);
        hi = ceil(pos);

        if lo == hi
            q(i) = x(lo);
        else
            w = pos - lo;
            q(i) = (1 - w) * x(lo) + w * x(hi);
        end
    end

    for i = 2:numel(q)
        if q(i) <= q(i-1)
            q(i) = q(i-1) + eps(max(abs(q(i-1)), 1));
        end
    end
end

function y = normalize01(x)
    x = double(x);
    valid = isfinite(x);

    y = zeros(size(x));

    if ~any(valid)
        return;
    end

    xmin = min(x(valid));
    xmax = max(x(valid));

    if xmax <= xmin
        y(valid) = 0;
    else
        y(valid) = (x(valid) - xmin) / (xmax - xmin);
    end

    y(~valid) = 0;
end

function [counts, labels] = groupStringCounts(s)
    s = string(s);
    [labels, ~, id] = unique(s);
    counts = accumarray(id, 1);
end

function [topVals, topIdx] = topK(x, k)
    x = double(x(:));
    k = min(k, numel(x));

    [~, order] = sort(x, "descend");

    topIdx = order(1:k);
    topVals = x(topIdx);
end

function distKm = nearestPointDistanceKmBlock(queryLon, queryLat, refLon, refLat, blockSize)
    nq = numel(queryLon);
    distKm = inf(nq, 1);

    if isempty(refLon)
        distKm(:) = NaN;
        return;
    end

    for i0 = 1:blockSize:nq
        i1 = min(i0 + blockSize - 1, nq);

        qLon = queryLon(i0:i1);
        qLat = queryLat(i0:i1);

        minD = inf(numel(qLon), 1);

        for j0 = 1:blockSize:numel(refLon)
            j1 = min(j0 + blockSize - 1, numel(refLon));

            rLon = refLon(j0:j1);
            rLat = refLat(j0:j1);

            D = pairwiseHaversineKm(qLat, qLon, rLat, rLon);
            minD = min(minD, min(D, [], 2));
        end

        distKm(i0:i1) = minD;
    end
end

function D = pairwiseHaversineKm(latA, lonA, latB, lonB)
    R = 6371.0088;
    deg = pi / 180;

    latA = latA(:) * deg;
    lonA = lonA(:) * deg;
    latB = latB(:)' * deg;
    lonB = lonB(:)' * deg;

    dLat = latB - latA;
    dLon = lonB - lonA;

    A = sin(dLat / 2) .^ 2 + cos(latA) .* cos(latB) .* sin(dLon / 2) .^ 2;
    C = 2 * atan2(sqrt(A), sqrt(max(1 - A, 0)));

    D = R * C;
end

function idx = sampleIndex(idx, maxN)
    idx = idx(:);

    if isempty(idx)
        return;
    end

    if numel(idx) > maxN
        idx = idx(randperm(numel(idx), maxN));
    end
end

function plotPredObservedNoLine(qObs, qPred, trainEdges, valEdges, testEdges)
    maxEach = 4000;

    tr = sampleIndex(trainEdges, maxEach);
    va = sampleIndex(valEdges, maxEach);
    te = sampleIndex(testEdges, maxEach);

    scatter(qObs(tr), qPred(tr), 8, "filled"); hold on;
    scatter(qObs(va), qPred(va), 8, "filled");
    scatter(qObs(te), qPred(te), 8, "filled");

    xlabel("Observed flow (veh h^{-1})");
    ylabel("Predicted flow (veh h^{-1})");
    legend(["Train", "Validation", "Test"], "Location", "best");
end

function applyFigureStyle(figHandle, fontName, fontSize)
    ax = findall(figHandle, "Type", "axes");

    for i = 1:numel(ax)
        set(ax(i), ...
            "FontName", fontName, ...
            "FontSize", fontSize, ...
            "LineWidth", 0.8, ...
            "Box", "on");
    end

    txt = findall(figHandle, "Type", "text");

    for i = 1:numel(txt)
        set(txt(i), "FontName", fontName, "FontSize", fontSize);
    end

    lgd = findall(figHandle, "Type", "legend");

    for i = 1:numel(lgd)
        set(lgd(i), "FontName", fontName, "FontSize", fontSize);
    end
    pax = findall(figHandle, "Type", "polaraxes");

    for i = 1:numel(pax)
    set(pax(i), ...
        "FontName", fontName, ...
        "FontSize", fontSize, ...
        "LineWidth", 0.8);
    end
end

function saveFigureIfNeeded(figHandle, outputFolder, baseName, saveFlag)
    if ~saveFlag
        return;
    end

    pngFile = fullfile(outputFolder, baseName + ".png");
    figFile = fullfile(outputFolder, baseName + ".fig");

    try
        exportgraphics(figHandle, pngFile, "Resolution", 300);
    catch
        saveas(figHandle, pngFile);
    end

    try
        savefig(figHandle, figFile);
    catch
    end
end

function [degUnique, nodeCount, cameraShare] = degreeCameraStats(deg, hasCamera)
    deg = double(deg(:));
    hasCamera = logical(hasCamera(:));

    valid = isfinite(deg);
    deg = deg(valid);
    hasCamera = hasCamera(valid);

    degUnique = unique(deg);
    nodeCount = zeros(numel(degUnique), 1);
    cameraShare = zeros(numel(degUnique), 1);

    for i = 1:numel(degUnique)
        idx = deg == degUnique(i);
        nodeCount(i) = nnz(idx);
        cameraShare(i) = mean(double(hasCamera(idx)));
    end
end

function meanByBin = fixedBinMean(x, y, numBins, xmin, xmax)
    x = double(x(:));
    y = double(y(:));

    valid = isfinite(x) & isfinite(y) & x >= xmin & x < xmax;
    x = x(valid);
    y = y(valid);

    bin = floor((x - xmin) / ((xmax - xmin) / numBins)) + 1;
    bin(bin < 1) = 1;
    bin(bin > numBins) = numBins;

    sumY = accumarray(bin, y, [numBins, 1], @sum, NaN);
    countY = accumarray(bin, 1, [numBins, 1], @sum, 0);

    meanByBin = sumY ./ max(countY, 1);
    meanByBin(countY == 0) = NaN;
end

function [xCDF, fCDF] = empiricalCDF(x)
    x = double(x(:));
    x = x(isfinite(x));

    if isempty(x)
        xCDF = NaN;
        fCDF = NaN;
        return;
    end

    xCDF = sort(x);
    n = numel(xCDF);
    fCDF = (1:n)' / n;
end

function [xMid, yMean] = binnedMeanCurve(x, y, numBins)
    x = double(x(:));
    y = double(y(:));

    valid = isfinite(x) & isfinite(y);
    x = x(valid);
    y = y(valid);

    if isempty(x)
        xMid = NaN;
        yMean = NaN;
        return;
    end

    edges = localQuantileVector(x, linspace(0, 1, numBins + 1));
    edges(1) = -inf;
    edges(end) = inf;

    bin = discretize(x, edges);

    xMid = nan(numBins, 1);
    yMean = nan(numBins, 1);

    for b = 1:numBins
        idx = bin == b;

        if any(idx)
            xMid(b) = mean(x(idx), "omitnan");
            yMean(b) = mean(y(idx), "omitnan");
        end
    end
end

function [xMid, q25, q50, q75] = binnedQuantileCurve(x, y, numBins)
    x = double(x(:));
    y = double(y(:));

    valid = isfinite(x) & isfinite(y);
    x = x(valid);
    y = y(valid);

    if isempty(x)
        xMid = NaN;
        q25 = NaN;
        q50 = NaN;
        q75 = NaN;
        return;
    end

    edges = localQuantileVector(x, linspace(0, 1, numBins + 1));
    edges(1) = -inf;
    edges(end) = inf;

    bin = discretize(x, edges);

    xMid = nan(numBins, 1);
    q25 = nan(numBins, 1);
    q50 = nan(numBins, 1);
    q75 = nan(numBins, 1);

    for b = 1:numBins
        idx = bin == b;

        if any(idx)
            xMid(b) = mean(x(idx), "omitnan");
            q25(b) = localPercentile(y(idx), 25);
            q50(b) = localPercentile(y(idx), 50);
            q75(b) = localPercentile(y(idx), 75);
        end
    end
end

function [xCenters, yCenters, zGrid] = twoDimensionalBinnedMeanGrid(x, y, z, nx, ny)
    x = double(x(:));
    y = double(y(:));
    z = double(z(:));

    valid = isfinite(x) & isfinite(y) & isfinite(z);
    x = x(valid);
    y = y(valid);
    z = z(valid);

    if isempty(x)
        xCenters = nan(nx, 1);
        yCenters = nan(ny, 1);
        zGrid = nan(ny, nx);
        return;
    end

    xmin = min(x);
    xmax = max(x);
    ymin = min(y);
    ymax = max(y);

    if xmax <= xmin
        xmax = xmin + eps(max(abs(xmin), 1));
    end
    if ymax <= ymin
        ymax = ymin + eps(max(abs(ymin), 1));
    end

    xEdges = linspace(xmin, xmax, nx + 1);
    yEdges = linspace(ymin, ymax, ny + 1);

    xCenters = 0.5 * (xEdges(1:end-1) + xEdges(2:end));
    yCenters = 0.5 * (yEdges(1:end-1) + yEdges(2:end));

    xb = discretize(x, xEdges);
    yb = discretize(y, yEdges);

    xb(x == xmax) = nx;
    yb(y == ymax) = ny;

    zGrid = nan(ny, nx);

    for ix = 1:nx
        for iy = 1:ny
            idx = xb == ix & yb == iy;
            if any(idx)
                zGrid(iy, ix) = mean(z(idx), "omitnan");
            end
        end
    end
end

function [thetaMid, yMean] = circularBinnedMean(theta, y, numBins)
    theta = double(theta(:));
    y = double(y(:));

    valid = isfinite(theta) & isfinite(y);
    theta = theta(valid);
    y = y(valid);

    theta = mod(theta, 2*pi);
    edges = linspace(0, 2*pi, numBins + 1);

    thetaMid = 0.5 * (edges(1:end-1) + edges(2:end))';
    yMean = nan(numBins, 1);

    bin = discretize(theta, edges);

    for b = 1:numBins
        idx = bin == b;
        if any(idx)
            yMean(b) = mean(y(idx), "omitnan");
        end
    end

    if any(isnan(yMean))
        yMean = fillmissing(yMean, "nearest");
    end
end

function [lags, ac] = localAutocorr(x, maxLag)
    x = double(x(:));
    x(~isfinite(x)) = NaN;
    mu = mean(x, "omitnan");
    x = x - mu;
    x(~isfinite(x)) = 0;

    denom = sum(x .^ 2);
    lags = (0:maxLag)';
    ac = zeros(numel(lags), 1);

    if denom <= 0
        ac(:) = NaN;
        return;
    end

    for i = 1:numel(lags)
        L = lags(i);
        if L == 0
            ac(i) = 1;
        else
            ac(i) = sum(x(1:end-L) .* x(1+L:end)) / denom;
        end
    end
end

function [lags, cc] = localCrossCorr(x, y, maxLag)
    x = double(x(:));
    y = double(y(:));

    x(~isfinite(x)) = NaN;
    y(~isfinite(y)) = NaN;

    x = x - mean(x, "omitnan");
    y = y - mean(y, "omitnan");

    x(~isfinite(x)) = 0;
    y(~isfinite(y)) = 0;

    lags = (-maxLag:maxLag)';
    cc = zeros(numel(lags), 1);

    denom = sqrt(sum(x .^ 2) * sum(y .^ 2));

    if denom <= 0
        cc(:) = NaN;
        return;
    end

    for i = 1:numel(lags)
        L = lags(i);

        if L < 0
            La = abs(L);
            cc(i) = sum(x(1+La:end) .* y(1:end-La)) / denom;
        elseif L > 0
            cc(i) = sum(x(1:end-L) .* y(1+L:end)) / denom;
        else
            cc(i) = sum(x .* y) / denom;
        end
    end
end

function C = localCorrMatrix(X)
    X = double(X);
    X(~isfinite(X)) = NaN;

    [~, p] = size(X);
    C = eye(p);

    for i = 1:p
        xi = X(:, i);
        for j = i+1:p
            xj = X(:, j);
            valid = isfinite(xi) & isfinite(xj);

            if nnz(valid) < 3
                cij = NaN;
            else
                a = xi(valid) - mean(xi(valid));
                b = xj(valid) - mean(xj(valid));
                denom = sqrt(sum(a .^ 2) * sum(b .^ 2));
                if denom > 0
                    cij = sum(a .* b) / denom;
                else
                    cij = NaN;
                end
            end

            C(i, j) = cij;
            C(j, i) = cij;
        end
    end
end

function y = reluStable(x)
    y = max(x, 0);
end

function [yHat, cache] = decoderForward(X, W1, b1, W2, b2, dropoutRate, useDropout)
    Z1 = X * W1 + b1;
    H1 = reluStable(Z1);

    if useDropout && dropoutRate > 0
        dropoutMask = double(rand(size(H1)) > dropoutRate) / max(1 - dropoutRate, eps);
        H1Used = H1 .* dropoutMask;
    else
        dropoutMask = ones(size(H1));
        H1Used = H1;
    end

    z = H1Used * W2 + b2;
    yHat = softplusStable(z);
    dy_dz = sigmoidStable(z);

    cache.Z1 = Z1;
    cache.H1 = H1;
    cache.H1Used = H1Used;
    cache.dropoutMask = dropoutMask;
    cache.z = z;
    cache.dy_dz = dy_dz;
end

function [param, mState, vState] = adamUpdate(param, grad, mState, vState, step, lr, beta1, beta2, epsAdam)
    mState = beta1 * mState + (1 - beta1) * grad;
    vState = beta2 * vState + (1 - beta2) * (grad .^ 2);

    mHat = mState / (1 - beta1 ^ step);
    vHat = vState / (1 - beta2 ^ step);

    param = param - lr * mHat ./ (sqrt(vHat) + epsAdam);
end