function features = tkeo(sig, fs, TimeVec)
    % TKEO descriptors aligned to the CQCC frame timestamps.
    % Descriptor 1: mean absolute TKEO (used by the selected experiment).
    % Descriptor 2: standard deviation (computed but not used by the model).

    if size(sig, 2) > 1
        sig = mean(sig, 2);
    end
    sig = sig(:);

    if numel(sig) < 3
        error('Audio signal is too short for TKEO.');
    end

    tkeo_signal = zeros(size(sig));
    tkeo_signal(2:end-1) = ...
        sig(2:end-1).^2 - sig(1:end-2).*sig(3:end);

    tkeo_signal(1) = tkeo_signal(2);
    tkeo_signal(end) = tkeo_signal(end-1);

    frame_length = round(0.025 * fs);
    num_frames = length(TimeVec);
    features = zeros(num_frames, 2);

    for m = 1:num_frames
        center_idx = round(TimeVec(m) * fs);
        start_idx = center_idx - floor(frame_length/2) + 1;
        end_idx = start_idx + frame_length - 1;

        if start_idx < 1
            right_end = min(end_idx, length(tkeo_signal));
            frame = [repmat(tkeo_signal(1), 1-start_idx, 1); ...
                     tkeo_signal(1:right_end)];
            if numel(frame) < frame_length
                frame(end+1:frame_length,1) = tkeo_signal(end);
            end
        elseif end_idx > length(tkeo_signal)
            left_start = max(start_idx, 1);
            frame = [tkeo_signal(left_start:end); ...
                     repmat(tkeo_signal(end), end_idx-length(tkeo_signal), 1)];
        else
            frame = tkeo_signal(start_idx:end_idx);
        end

        features(m,1) = mean(abs(frame));
        features(m,2) = std(frame);
    end
end
